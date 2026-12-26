# Free bending modes

[`free_bending_modes`](../../beam.py) finds the natural frequencies and
bending shapes of a bar with both ends free. It uses the Timoshenko beam
stiffness `K` and the distribution of mass and rotary inertia `M` to solve
`K φ = λ M φ`. After excluding rigid translation and rotation, each remaining
mode has frequency `√λ / (2π)` in Hz. Multiplying both inertia densities by
four at fixed stiffness halves every frequency.
