"""Batched quasi-static loading of beams with a shared point-load response."""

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
