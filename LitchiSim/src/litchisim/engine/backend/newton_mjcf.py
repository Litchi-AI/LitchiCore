"""Run compiled MJCF scenes through Newton's GPU SolverMuJoCo.

These scenes address geoms, flexes, actuators and equality rows by compiled
index. Round-tripping them through a second XML compiler changes those indices
and can lose flexes. Adapt the *conversion* hooks in Newton 1.9 instead.
Newton owns the step, timestep, device scope and Warp execution. Controllers
and feedback kernels share the solver's device allocations in MJCF order.
"""

from copy import copy

import mujoco as mj
import newton
import numpy as np
import warp as wp

from .custom.device import cuda_device


@wp.func
def _rotation(q: wp.quat):
    # MJWarp stores wxyz even though Warp's quaternion operations expect xyzw.
    return wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))


@wp.kernel(enable_backward=False)
def _rotation_matrices(
    body: wp.array2d(dtype=wp.quat),
    geom: wp.array2d(dtype=wp.quat),
    site: wp.array2d(dtype=wp.quat),
    xmat: wp.array2d(dtype=wp.mat33),
    geom_xmat: wp.array2d(dtype=wp.mat33),
    site_xmat: wp.array2d(dtype=wp.mat33),
):
    world, i = wp.tid()
    if i < body.shape[1]:
        xmat[world, i] = _rotation(body[world, i])
    if i < geom.shape[1]:
        geom_xmat[world, i] = _rotation(geom[world, i])
    if i < site.shape[1]:
        site_xmat[world, i] = _rotation(site[world, i])


class CompiledSolver(newton.solvers.SolverMuJoCo):
    """Single in-place state for a batch of identical compiled scenes.

    The MJCF namespace carries generalized coordinates in MJCF order (wxyz).
    Do not expose them as Newton joint_q (xyzw). This adapter is private to
    MJCF controllers. Standard Newton scenes use SolverMuJoCo directly.
    """

    def __init__(self, model, data, *, device, num_envs, contacts, rows, batch_sizes=None, ccd_contacts=None):
        device = cuda_device(device)
        if data.model is not model:
            raise ValueError("initial state belongs to another model")
        with wp.ScopedDevice(device):
            scene = newton.Model(device)
            scene.mjcf = model
            scene.world_count = num_envs
            types = [
                newton.GeoType.__members__.get(
                    mj.mjtGeom(int(g)).name.removeprefix("mjGEOM_"), newton.GeoType.NONE
                )
                for g in model.geom_type
            ]
            scene.shape_type = wp.array(np.tile(types, num_envs), dtype=wp.int32)
            scene.shape_count = len(types) * num_envs
            self._initial = data
            self._batch_sizes = batch_sizes
            self._ccd_contacts = ccd_contacts
            super().__init__(
                scene,
                use_mujoco_cpu=False,
                use_mujoco_contacts=True,
                update_data_interval=0,
                nconmax=contacts,
                njmax=rows,
            )
            del self._initial
            self.state = newton.State()
            self.control = newton.Control()
            self.state.mjcf = self.mjw_data
            self.control.mjcf = self.mjw_data.ctrl
            self._preserved = None
            self._matrix_shape = None
            flags = self._mujoco_warp.OverflowType
            self.iteration_flags = int(flags.ITERATIONS | flags.LS_ITERATIONS)

    def enable_matrices(self):
        """Bind stable device buffers for CUDA controllers that consume rotation matrices."""
        d = self.mjw_data
        d.xmat = wp.empty(d.xquat.shape, dtype=wp.mat33, device=self.device)
        d.geom_xmat = wp.empty(d.geom_xquat.shape, dtype=wp.mat33, device=self.device)
        d.site_xmat = wp.empty(d.site_xquat.shape, dtype=wp.mat33, device=self.device)
        self._matrix_shape = (d.nworld, max(d.xquat.shape[1], d.geom_xquat.shape[1], d.site_xquat.shape[1]))
        self._refresh_matrices()

    def _refresh_matrices(self):
        # MJWarp 4.1 only maintains quaternions. Keep matrices in the same
        # graph as the pose update, including pre-control and reset passes.
        if self._matrix_shape is not None:
            d = self.mjw_data
            wp.launch(
                _rotation_matrices, self._matrix_shape,
                inputs=[d.xquat, d.geom_xquat, d.site_xquat],
                outputs=[d.xmat, d.geom_xmat, d.site_xmat], device=self.device,
            )

    def check_storage(self, data):
        """Catch lost candidates even when the final contact count fits."""
        flags = data.overflow.numpy()
        # Iteration limits have separate convergence diagnostics.
        if flags.size == 1 and (int(flags[0]) & ~self.iteration_flags) == 0:
            return
        failed = np.flatnonzero(flags & ~self.iteration_flags)
        if failed.size:
            world = int(failed[0])
            reason = self._mujoco_warp.OverflowType(int(flags[world]) & ~self.iteration_flags)
            raise RuntimeError(f"Newton MJCF storage overflow in world {world} ({reason.name})")

    def _convert_to_mjc(self, model, *, nconmax, njmax, **options):
        """Use the compiled model verbatim, including explicit contact pairs."""
        self.mj_model = model.mjcf
        compiled = self.mj_model
        if (np.any(compiled.geom_margin) or np.any(compiled.pair_margin)) and np.isin(
            compiled.geom_type, [mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_MESH]
        ).any():
            # MJWarp rejects nonzero box/mesh margins under these CCD modes.
            # Preserve authored margins and leave the controller's model alone.
            compiled = copy(compiled)
            compiled.opt.disableflags |= mj.mjtDisableBit.mjDSBL_MULTICCD | mj.mjtDisableBit.mjDSBL_NATIVECCD
        if compiled.opt.ccd_tolerance < 1.0e-4:
            # MJWarp GJK uses epsilon = 0.5 * ccd_tolerance^2 in FP32; MuJoCo's
            # 1e-6 default underflows below FP32 noise on curved/mesh pairs.
            if compiled is self.mj_model:
                compiled = copy(compiled)
            compiled.opt.ccd_tolerance = 1.0e-4
        self.mjw_model = self._mujoco_warp.put_model(compiled, batch_sizes=self._batch_sizes)
        self.mjw_data = self._mujoco_warp.put_data(
            self.mj_model,
            self._initial,
            nworld=model.world_count,
            nconmax=nconmax,
            njmax=njmax,
            nccdmax=self._ccd_contacts,
        )

    def _apply_mjc_control(self, model, state, control, mj_data):
        # Control kernels write directly to the input buffer, including during
        # graph capture. Reject a different allocation instead of losing inputs.
        if state.mjcf is not mj_data or control.mjcf is not mj_data.ctrl:
            raise ValueError("compiled MJCF stepping requires the bound state and control")

    def _update_newton_state(self, model, state, mj_data, *, state_prev, observables):
        if state is not state_prev or state.mjcf is not mj_data or observables is not None:
            raise ValueError("compiled MJCF feedback uses the in-place solver state")

    def advance(self, dt):
        self.step(self.state, self.state, self.control, None, dt)
        self._refresh_matrices()

    def evaluate(self, dt):
        """Compute contact loads at this pose without advancing the trajectory.

        Newton exposes a complete step. Keep its computed forces and Cartesian
        caches, restoring only integration variables on the device.
        """
        if self._preserved is None:
            d = self.mjw_data
            self._preserved = [(v, wp.empty_like(v)) for v in (d.time, d.qpos, d.qvel, d.act, d.qacc_warmstart, d.qacc) if v.size]
        for value, saved in self._preserved:
            wp.copy(saved, value)
        self.advance(dt)
        for value, saved in self._preserved:
            wp.copy(value, saved)

    def prepare_control(self):
        """Refresh the pre-control pose, constraint geometry and bias terms."""
        self._mujoco_warp.fwd_position(self.mjw_model, self.mjw_data)
        self._mujoco_warp.fwd_velocity(self.mjw_model, self.mjw_data)
        self._refresh_matrices()

    def kinematics(self, *, com=False, collisions=False):
        backend, m, d = self._mujoco_warp, self.mjw_model, self.mjw_data
        if collisions:
            backend.fwd_position(m, d)
        else:
            backend.kinematics(m, d)
            if com:
                backend.com_pos(m, d)
        if com:
            backend.com_vel(m, d)
        self._refresh_matrices()

    def reset_worlds(self):
        self._mujoco_warp.reset_data(self.mjw_model, self.mjw_data)
        self._refresh_matrices()


def contact_forces(solver, ids, world_frame, result):
    """Read the impulses produced by the Newton step in the requested frame."""
    _, backend = solver.import_mujoco()
    backend.contact_force(solver.mjw_model, solver.mjw_data, ids, world_frame, result)


class Feedback:
    """Stage all small state arrays in a single CUDA graph at a controller tick."""

    def __init__(self, solver):
        self.device = solver.device
        self.state = copy(solver.mjw_data)
        self.state.contact = copy(self.state.contact)
        self.state.efc = copy(self.state.efc)
        copies = []
        # Bound pinned memory per live world. Large Jacobians beyond this
        # budget use get_data_into's usual device-to-host copy on demand.
        budget = 16 * 1024**2
        for group in (self.state, self.state.contact, self.state.efc):
            for name, src in vars(group).items():
                if not isinstance(src, wp.array) or not src.size or not src.device.is_cuda:
                    continue
                if src.capacity > budget or not src.is_contiguous:
                    continue
                dst = wp.empty_like(src, device="cpu", pinned=True)
                setattr(group, name, dst)
                copies.append((dst, src))
                budget -= src.capacity
        with wp.ScopedCapture(device=self.device) as cap:
            for dst, src in copies:
                wp.copy(dst, src)
        self.graph = cap.graph

    def fetch(self):
        wp.capture_launch(self.graph)
        wp.synchronize_stream(wp.get_stream(self.device))
        return self.state


def read_state(solver, data, *, snapshot=None):
    """Materialize one solved world for a host controller or recorder."""
    _, backend = solver.import_mujoco()
    backend.get_data_into(data, solver.mj_model, solver.mjw_data if snapshot is None else snapshot)
    # Warp exports the current two-column field. MuJoCo keeps independent
    # legacy scalars as well, used by some of the original controllers.
    if data.ncon:
        data.contact.geom1[:] = data.contact.geom[:, 0]
        data.contact.geom2[:] = data.contact.geom[:, 1]


def sync_parameters(solver, *names):
    """Publish a single-world controller's edits to the live Warp model."""
    if solver.mjw_data.nworld != 1:
        raise ValueError("host parameter updates require one world")
    for name in names:
        getattr(solver.mjw_model, name).assign(getattr(solver.mj_model, name)[None])
    if solver.mj_model.neq:
        solver.mjw_data.eq_active.assign(solver.mj_data.eq_active[None])
