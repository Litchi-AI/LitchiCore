"""Newton VBD damping history for prescribed moving particle boundaries."""
import warp as wp
import newton

@wp.kernel
def _restore_pin_history(previous: wp.array(dtype=wp.vec3), ids: wp.array(dtype=wp.int32),
        anchor: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    anchor[ids[i]] = previous[i]


class MovingBoundaryVBD(newton.solvers.SolverVBD):
    """Keep the Newton VBD damping anchor across prescribed clamp motion."""
    def __init__(self, *args, pin_ids, pin_history, **kwargs):
        super().__init__(*args, **kwargs)
        self._grip_ids, self._grip_history = pin_ids, pin_history

    def _initialize_particles(self, state_in, state_out, contacts, dt):
        super()._initialize_particles(state_in, state_out, contacts, dt)
        # VBD snapshots the already-driven input. Restore only its old clamp
        # positions for strain-rate damping and final velocity, not current poses.
        if len(self._grip_ids):
            wp.launch(_restore_pin_history, dim=len(self._grip_ids),
                inputs=[self._grip_history, self._grip_ids, self.particle_q_prev], device=self.device)
