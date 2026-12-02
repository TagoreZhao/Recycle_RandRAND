# PDE solution animation

Ordinary regeneration reads `data/solution.npz`: run `python render.py`.
This folder preserves the production mesh and original MATLAB assembly,
coefficient, solver and cosine-mode routines, plus the complete adapted
renderer. `inputs.json` records copied-source hashes.

The original report solver computed solution states in memory but did not
save them. A search across the permitted repositories found no suitable
saved sphere solution trajectory. `generate.py` therefore ran a new
**solution-only** realization, without rerunning any solver comparison.

The calculation uses the saved 7446-node mesh, dt=1, sigma=0.3, ten
unnormalized cosine modes, zero initial condition, and the original
latitude-banding coefficient. NumPy PCG64 seed 20261201 gives a new realization,
not a reconstruction of the benchmark's MATLAB RNG history. All 100 states,
99 noise increments, evaluated noise modes and solve residuals are saved.
`data/generation.json` records parameters and generation-code hashes.

If the generation cache is missing, run `python generate.py` first.
Use `python generate.py --force` to intentionally replace the derived cache.
Rendering never invokes the solver and uses 45 actual saved states without
temporal interpolation. Colors use one fixed symmetric logarithmic scale
(base 10, linear threshold 0.01, linear scale 0.7), labeled on the colorbar.
This shows small signed fluctuations without changing their values.

The GIF plays forward then backward with accurate time labels; the trajectory
is not periodic. Output: `../../assets/pde_solution/`, including the GIF,
annotated poster, background crop, individual frames and storyboard.
