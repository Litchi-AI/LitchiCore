"""CUDA point loading of supported beams and free vibration of independent bars."""

import numpy as np
import warp as wp


def cuda_response(beam, loads, station, device):
    """Solve both static RHS together once on CUDA for a small fixed fixture."""
    import torch

    from .beam import BeamEquilibrium, PointLoadResponse
    from .device import cuda_device

    device = str(cuda_device(device))
    loads = np.asarray(loads, dtype=np.float64)
    if loads.shape != beam.stations_m.shape or not np.isfinite(loads).all():
        raise ValueError("provide one finite transverse force per station")
    # Assemble the fixed geometry once. No dense matrix is replicated per world.
    dofs = np.flatnonzero(beam.free)
    system = torch.as_tensor(beam.stiffness.toarray(), device=device)
    free = torch.as_tensor(dofs, device=device)
    rhs = torch.zeros((system.shape[0], 2), dtype=torch.float64, device=device)
    rhs[::2, 0] = torch.as_tensor(loads, device=device)
    rhs[2 * station, 1] = 1.0
    u = torch.zeros_like(rhs)
    u[free] = torch.linalg.solve(system[free][:, free], rhs[free])
    supports = torch.as_tensor(beam.support_dofs, device=device)
    reactions = (rhs - system @ u)[supports]
    # Setup needs the tared profile for the fixture mesh and initial nose gap.
    columns = torch.cat((u[::2], u[1::2], reactions)).T.cpu().numpy()
    n = len(loads)
    tare, unit = (BeamEquilibrium(row[:n], row[n : 2 * n], row[-2:], 0.0) for row in columns)
    return PointLoadResponse(station, tare, unit, float(loads.sum()))


@wp.kernel
def _apply(
    amplitudes: wp.array(dtype=wp.float64),
    factor: wp.float64,
    offset: wp.float64,
    imposed_depth: bool,
    station: int,
    weight: wp.float64,
    tare: wp.array(dtype=wp.float64),
    unit: wp.array(dtype=wp.float64),
    state: wp.array2d(dtype=wp.float64),
):
    env, col = wp.tid()
    zero = wp.float64(0.0)
    end = tare.shape[0]
    command = offset + amplitudes[env] * factor
    force = command
    if imposed_depth:
        force = wp.max(zero, (command - tare[station]) / unit[station])
    # Columns are all transverse DOFs, all rotations, left and right reactions.
    # Every thread computes its own load, avoiding a second global launch.
    state[env, col] = tare[col] + force * unit[col]
    if col == station:
        increment = force * unit[station]
        depth = tare[station] + increment
        if imposed_depth:
            depth = command
        left = tare[end - 2] + force * unit[end - 2]
        right = tare[end - 1] + force * unit[end - 1]
        state[env, end] = depth
        state[env, end + 1] = force
        state[env, end + 2] = wp.max(state[env, end + 2], force)
        state[env, end + 3] = wp.max(state[env, end + 3], increment)
        state[env, end + 4] = wp.max(state[env, end + 4], wp.abs(left + right - weight - force))


class PointLoadBatch:
    """Device-resident point loading. Commands are offset + amplitudes * factor.

    State columns hold deflections, rotations, support reactions, actuator
    depth, force, peak force, peak increment and worst imbalance in SI units.
    Amplitudes may be updated on the device between calls.
    """

    def __init__(self, response, amplitudes, *, device, displacement=False, offset=0.0):
        a = np.asarray(amplitudes, dtype=float)
        if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or not np.isfinite(offset):
            raise ValueError("one finite amplitude per world and a finite offset are required")
        self.device = wp.get_device(device)
        self.amplitudes = wp.array(a, dtype=wp.float64, device=self.device)
        self.response = response
        self.offset = float(offset)
        self.displacement = bool(displacement)

        def pack(s):
            return wp.array(
                np.r_[s.deflection_m, s.rotation_rad, s.support_reactions_n],
                dtype=wp.float64,
                device=self.device,
            )

        self.tare = pack(response.tare)
        self.unit = pack(response.unit)
        self.state = wp.zeros((len(a), len(self.tare) + 5), dtype=wp.float64, device=self.device)
        self._command = wp.launch(
            _apply,
            dim=(len(a), len(self.tare)),
            device=self.device,
            inputs=[
                self.amplitudes,
                0.0,
                self.offset,
                self.displacement,
                int(response.station),
                response.weight_n,
                self.tare,
                self.unit,
                self.state,
            ],
            record_cmd=True,
        )
        self._command.launch()

    def step(self, factor=1.0):
        if not np.isfinite(factor):
            raise ValueError("load factor must be finite")
        self._command.set_param_by_name("factor", float(factor))
        self._command.launch()

    def reset(self):
        """Restore the start command and clear the running extrema."""
        self.state.zero_()
        self.step(0.0)


def _batched_eigh(matrix):
    """Solve symmetric systems on the current CUDA stream, overwriting matrix.

    PyTorch can dispatch one eigensolve per matrix. The CUDA 13 API also
    batches systems larger than the 32-DOF Jacobi limit. Use PyTorch's CUDA
    path on installations without that API.
    """
    import ctypes as c
    import sys
    import torch

    if not (torch.version.cuda or "").startswith("13."):
        return torch.linalg.eigh(matrix)
    try:
        lib = c.CDLL("cusolver64_12.dll" if sys.platform == "win32" else "libcusolver.so.12")
    except OSError:
        return torch.linalg.eigh(matrix)

    def call(name, *args):
        status = getattr(lib, "cusolverDn" + name)(*args)
        if status:
            raise RuntimeError(f"cuSOLVER {name} failed with status {status}")

    ptr, integer, size = c.c_void_p, c.c_int64, c.c_size_t
    handle, params = ptr(), ptr()
    batch, n, _ = matrix.shape
    values = matrix.new_empty((batch, n))
    info = torch.empty(batch, dtype=torch.int32, device=matrix.device)
    call("Create", c.byref(handle))
    try:
        call("SetStream", handle, ptr(torch.cuda.current_stream().cuda_stream))
        call("CreateParams", c.byref(params))
        # Compute eigenvectors, read lower triangle, use CUDA_R_64F throughout.
        vector, lower, fp64 = 1, 0, 1
        args = (handle, params, vector, lower, integer(n), fp64, ptr(matrix.data_ptr()),
                integer(n), fp64, ptr(values.data_ptr()), fp64)
        gpu_bytes, host_bytes = size(), size()
        call("XsyevBatched_bufferSize", *args, c.byref(gpu_bytes), c.byref(host_bytes), integer(batch))
        work = torch.empty(gpu_bytes.value, dtype=torch.uint8, device=matrix.device)
        host = c.create_string_buffer(host_bytes.value)
        call("XsyevBatched", *args, ptr(work.data_ptr()), gpu_bytes, host, host_bytes,
             ptr(info.data_ptr()), integer(batch))
        # This setup boundary also keeps the host workspace alive until done.
        if info.any().item():
            raise RuntimeError(f"beam eigensolve failed with info {info.tolist()}")
    finally:
        if params:
            call("DestroyParams", params)
        call("Destroy", handle)
    # cuSOLVER returns column-major eigenvectors.
    return values, matrix.mT


def _elastic_modes(rows, count):
    """Mass-weight the same midpoint shear and bending elements as beam.py."""
    import torch

    lengths = rows[:, :-4]
    ei, kga, mass, inertia = rows[:, -4:].unbind(1)
    batch, elements = lengths.shape
    weights = rows.new_zeros((batch, elements + 1))
    weights[:, :-1] += lengths * 0.5
    weights[:, 1:] += lengths * 0.5
    densities = torch.stack((mass, inertia), dim=1)
    inv_sqrt = (weights[:, :, None] * densities[:, None, :]).flatten(1).rsqrt()

    bend = rows.new_tensor([0., -1., 0., 1.])
    ones = torch.ones_like(lengths)
    shear = torch.stack((-ones, -0.5 * lengths, ones, -0.5 * lengths), dim=2)
    local = (ei[:, None, None, None] * torch.outer(bend, bend)
             + kga[:, None, None, None] * shear[..., None] * shear[..., None, :])
    local /= lengths[..., None, None]
    dofs = (2 * torch.arange(elements, device=rows.device)[:, None]
            + torch.arange(4, device=rows.device))
    n = 2 * (elements + 1)
    stiffness = rows.new_zeros((batch, n, n))
    # Alternating elements have disjoint entries. No unordered atomic sums.
    for parity in (0, 1):
        idx = dofs[parity::2]
        stiffness[:, idx[:, :, None], idx[:, None, :]] += local[:, parity::2]
    stiffness *= inv_sqrt[:, :, None]
    stiffness *= inv_sqrt[:, None, :]
    values, vectors = _batched_eigh(stiffness)
    # Both rigid motions are below every elastic eigenvalue.
    eigenvalues = values[:, 2:count + 2]
    shapes = inv_sqrt[:, :, None] * vectors[:, :, 2:count + 2]
    # Pick the same sign at the first end even when both ends tie in magnitude.
    shapes = torch.where(shapes[:, :1] < 0, -shapes, shapes)
    return eigenvalues, shapes


def cuda_modes(unique, inverse, count, device):
    """Solve only distinct beam systems, then gather independent per-bar modes."""
    import torch

    from .beam import BatchedBeamModes
    from .device import cuda_device

    device = str(cuda_device(str(device)))
    with torch.cuda.device(device):
        rows = torch.as_tensor(unique, device=device)
        # Bound both dense matrix storage and cuSOLVER workspace for long meshes.
        ndof = 2 * (rows.shape[1] - 3)
        chunk = max(1, min(256, 640_000 // (ndof * ndof)))
        parts = [_elastic_modes(part, count) for part in rows.split(chunk)]
        values = torch.cat([v for v, _ in parts])
        modes = torch.cat([q for _, q in parts])
        if not ((values > 0).all() & values.isfinite().all() & modes.isfinite().all()).item():
            raise RuntimeError("nonpositive or nonfinite elastic modes, check mesh conditioning")
        indices = torch.as_tensor(inverse, device=device)
        frequencies = values.sqrt().div_(2 * np.pi).index_select(0, indices)
        modes = modes.index_select(0, indices)
        return BatchedBeamModes(frequencies, modes[:, ::2], modes[:, 1::2], len(unique))
