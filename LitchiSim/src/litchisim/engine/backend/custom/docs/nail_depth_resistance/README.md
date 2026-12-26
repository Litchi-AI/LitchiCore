# Resistance to nail penetration

[`resistance`](../../../../../../../demos/industrial/hammer_nail/board.py)
sets the axial friction limit to `F0 + k max(x, 0)`. The advance `x` starts at
the nail's initial position, even if the nail is already partly embedded. With
an entry force of 10 N and a gradient of 500 N/m, advancing 4 mm raises the
limit to 12 N. Pulling back lowers it toward 10 N. MuJoCo uses this bound to
resolve friction during impact.
