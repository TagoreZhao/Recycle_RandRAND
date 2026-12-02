# Actual PDE spectrum and randomized range deflation

Ordinary regeneration reads the included full spectra: run `python render.py`.
`original/` preserves the coefficient/assembly routines and requested RandRAND
spectrum style reference. `inputs.json` identifies every copied input.

Two cached extreme-eigenpair files were found and copied. Their eigenpair
residuals against this slide's operator were too large to reuse;
`data/generation.json` records those compatibility checks.

`generate.py` assembled A=M+K(1) on the saved 7446-node production sphere mesh,
with the original latitude-banding coefficient (minimum 1, contrast 60).
It computed **all 7446 eigenvalues** before and after actual randomized range
deflation. No spectral tails are omitted or synthesized.

Independent Gaussian sketches use seed 20261202, 500 columns per tail and
four reorthogonalized power rounds:

```
Z = orth([orth(A^(-4) Omega_small), orth(A^4 Omega_large)])
H = Z^T A Z
E = I - ZZ^T + tau Z H^(-1) Z^T
tau = median(eigenvalues(A))
```

Inverse actions use sparse LU solves. Z consists of random range vectors,
not exact or cached eigenvectors. Curves are sorted descending and show actual
eigenvalues of A and E^(1/2) A E^(1/2). The diagnostic's tau differs from the
paper's tau=0.5 setting.

This is a **both-tail, single-operator illustration**. The paper instead
targets small modes after Incomplete Cholesky and recycles the basis. The
measured condition number changes from about 72779 to 30.7, mainly through
lifting the lower tail. Upper-tail trimming is modest and retained as measured.

The cache includes the sparse matrix, sketches, individual and combined range
bases, coarse matrix and full spectra. Independent sparse eigensolves checked
both ends against LAPACK results; residuals and code hashes are recorded.

If the generation cache is missing, run `python generate.py` before rendering.
It reuses existing spectra when available. Computation took about 27 seconds
with `OPENBLAS_NUM_THREADS=8`. No original benchmark comparisons were rerun.
