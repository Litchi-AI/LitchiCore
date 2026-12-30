# Resistance to nail penetration

The [CUDA batch](../../nail_batch.py) and
[scalar reference](../../../../../../../demos/industrial/hammer_nail/board.py)
set the axial dry-friction limit to `F0 + k max(x, 0)`. The advance `x`
starts at the nail's initial position, even if the nail is partly embedded.
With an entry force of 10 N and a gradient of 500 N/m, advancing 4 mm raises
the limit to 12 N. Pulling back lowers it toward 10 N. The native contact
solver determines the reaction, which can be lower than the limit.

Use a slide joint with positive friction loss in the compiled model. Give
`CudaMjStep` a separate `dof_frictionloss` row per world and pass the slide's
position and velocity indices to `NailBatch`. Entry force and gradient may
each be scalars or arrays of length `num_envs`. The time between limit
updates is `interval` native steps. The first step always uses the initial
depth. At each native tick, call `prepare()`, advance Newton, then call
`account()` to accumulate the resolved friction work in joules. This reads
the slide's own constraint address, separately from contact forces.
`reset()` restores the whole batch including rigid state and work.
`set_boards(entry, gradient)` replaces the material parameters for the next
reset. Validation and reading the device arrays are observation boundaries.

[The impact check](../../../../../../../benchmarks/check_nail.py)
launches a freely moving striker at the cap, compares measured force, work
and displacement with CPU MuJoCo, and replays the batch in reverse order.
Its late and missed strikes must have zero contact force. This is a test of
an axially guided nail in fixed wood with illustrative coefficients.
The model has no fracture, lateral yielding or nail bending.
