# Free bending modes

[`free_bending_modes`](../../beam.py) finds the natural frequencies and
bending shapes of a bar with both ends free. It uses the Timoshenko beam
stiffness `K` and the distribution of mass and rotary inertia `M` to solve
`K φ = λ M φ`. After excluding rigid translation and rotation, each remaining
mode has frequency `√λ / (2π)` in Hz. Multiplying both inertia densities by
four at fixed stiffness halves every frequency.

For fixture randomization, [`free_bending_modes_batch`](../../beam.py)
solves many free bars on CUDA in float64. Supply static station coordinates
as a vector or one row per bar. Each positive rigidity and inertia density
may be a scalar or a vector with one value per bar. All bars use the same
station count and may have nonuniform spacing. Exact repeats of element
lengths and properties share one eigensolve. The outputs have independent
storage for each bar.

The [GPU solver](../../beam_batch.py) assembles midpoint shear and bending
terms and solves the symmetric
system `M^(-1/2) K M^(-1/2)` in bounded chunks. The CUDA 13 implementation
uses cuSOLVER batched eigensolves. The portable CUDA path uses PyTorch.
Frequencies have shape `(bars, count)`. Transverse and rotation shapes each
have shape `(bars, stations, count)` and jointly satisfy `Φᵀ M Φ = I`.
The first transverse component sets the sign convention. Within a repeated
eigenvalue only the modal subspace is unique.

The chime fixture accepts `make_bars(spec, device="cuda:0")` for batched
tuning. Omitting the device preserves scalar SciPy setup. Run
`python benchmarks/check_beam_modes.py --sizes 1 64 512 4096` to compare
fixture preparation with SciPy. The timings include host preparation,
upload and the GPU solve. They exclude observation and simulation steps.
