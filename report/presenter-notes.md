# Presenter notes — 10 minutes

| Slide | Time | Elapsed |
|---|---:|---:|
| Title | 0:20 | 0:20 |
| Applications | 1:15 | 1:35 |
| Preconditioning | 1:15 | 2:50 |
| Case study | 1:25 | 4:15 |
| Bottlenecks | 1:30 | 5:45 |
| Method | 1:30 | 7:15 |
| Broader evidence | 1:30 | 8:45 |
| Limitations | 1:15 | 10:00 |

## 1. Title

Our question is how to accelerate a sequence of related linear systems by
recycling useful spectral information. Introduce the four course-project
authors and the mentors briefly.

## 2. Applications

Point to the three applications before discussing solvers. The PDE image shows
the **solution**, not diffusivity; GP hyperparameters change during training;
the regression example connects directly to the course's OLS, ridge and
multicollinearity topics. The solution animation is a new
seeded realization on the production mesh, separate from the original solver
comparison. Its labeled symmetric log color scale stays fixed throughout.

For regression, X is the m-by-p design matrix, y is the response vector, and
beta contains the coefficients. Assume centered data and regularize all
displayed coefficients. Minimizing ||X beta - y||_2^2 + lambda_j ||beta||_2^2
gives the normal equations (X^T X + lambda_j I) beta_j = X^T y. Lambda_j=0
recovers OLS; lambda_j>0 gives ridge. OLS is SPD when X has full column rank;
ridge is SPD for every positive lambda_j, including rank-deficient X.

Tuning the regularization parameter requires a sequence of related solves
with a fixed right-hand side. For X^T X=Q diag(mu_i) Q^T, every matrix A_j
has the same eigenvectors Q and eigenvalues mu_i+lambda_j. Multicollinearity
can make the small mu_i near zero, slowing CG for weakly regularized systems;
ridge lifts them. This shared subspace is a natural candidate for recycling.
Our method may accelerate iterative solves, depending on matrix size,
conditioning and setup cost; regression runtime benefits were not measured
in this paper. QR/SVD or specialized regularization-path solvers may also
be appropriate: the normal equations show the connection to linear systems.
One need not form X^T X explicitly; its action is v -> X^T(Xv), plus lambda_j v.

Dense direct factorization has cubic cost, while sparse factorization depends
on ordering and fill. Focus the discussion on CG for SPD systems. Define the
condition number as the ratio of the largest to smallest eigenvalue. The
standard CG error bound involves
`((sqrt(cond(A)) - 1)/(sqrt(cond(A)) + 1))^k`; spectrum clustering also matters.
The n~10^10 statement gives large-scale motivation, not the size of these
experiments. Size and ill-conditioning are distinct; refinement is one
mechanism connecting them. Transition from multicollinearity to preconditioning.

## 3. Preconditioning

Introduce a preconditioner as an SPD matrix P that approximates A and is
chosen so that the transformed system has clustered eigenvalues and a lower
condition number. Applying the preconditioner means applying P^(-1), which
approximates A^(-1). The slides use this traditional textbook convention;
the supplied paper instead names the inverse action P.
The symmetric transformation preserves the SPD structure needed by PCG:
substitute x=P^(-1/2)y into Ax=b, then multiply by P^(-1/2) on the left.
This gives P^(-1/2)AP^(-1/2), with y the transformed unknown. Square roots
describe the equivalent symmetric system; practical PCG applies P^(-1)
through factor solves and the deflation correction.
The spectrum is computed from the actual 7446-node sphere matrix at t=1,
with all eigenvalues sorted from largest to smallest. Two 500-column random
ranges target large and small modes using A and inverse actions. This
single-operator diagnostic targets both tails; page 6 describes the paper's
small-mode recycling method.

Conditioning changes from about 72779 to 30.7. The lower tail is lifted
strongly; the upper tail is trimmed modestly, as measured. This is not a
runtime claim. Cached eigenpairs were copied but failed operator-compatibility
checks, so they were not used as current eigenpairs.

## 4. Case study

Describe the heat equation on a closed sphere surface. The displayed mesh is
the cached production mesh, with 7446 nodes. The orange box marks the original
triangles magnified in the inset. The closed-surface stiffness has a
constant null mode, but adding the SPD mass matrix makes the time-step system
SPD. Fixed connectivity keeps its sparsity pattern unchanged as diffusivity
values evolve.

The cache has 100 stored states and 99 solves, using dt=1. Describe the
latitude-band motion using the still image in this PDF; the accompanying GIF
shows the full motion. Trace the orange iteration curve and compare it with
the rebuilt baselines. Next, examine how contrast and mesh refinement affect
these methods.

## 5. Bottlenecks

First explain the axes and the four methods. Contrast is a configured
coefficient parameter; it is not the measured max/min on every realized field.
On the right, the mesh becomes finer from left to right. Both vertical axes
are logarithmic, and smaller iteration counts are better.

The contrast sweep uses kmin=C^(-1/2), kmax=C^(1/2). Consecutive matrix
differences scale by sqrt(C)-1/sqrt(C) for its fixed drifting pattern. On
quasi-uniform surface meshes, n=O(h^(-2)). With bounded diffusivity,
cond(M+dt*K)=O(1+dt*h^(-2)), giving O(h^(-2)) at fixed dt. Cite Kamenski et al.
(2014) and Huang et al. (2021); do not extend this to all preconditioned
operators or arbitrary adaptive meshes.

Frozen Cholesky reuses a factor of the initial matrix. iChol and AMG are rebuilt
each step. Recycled deflation reuses the expensive basis but refreshes its
first-level iChol factor and coarse matrix. These refresh policies matter when
interpreting iterations and setup costs. Transition: what exactly is being
reused?

## 6. Method

R is the incomplete Cholesky factor. B is the symmetrically preconditioned
operator. Z approximates its small-eigenvalue subspace. The correction uses
the projector ZZ^T and the small matrix Z^T B Z, so rotating the basis inside
the same subspace does not change the preconditioner.

E is the SPD inverse action of the deflation layer. In the slides' textbook
convention, the full matrix is P=R E^(-1) R^T, and its inverse action is
P^(-1)=R^(-T) E R^(-1), as shown. This is the same operator applied in the
paper and experiments, with the full inverse action named P^(-1).

Explain two constructions: applying the exact inverse of B to random vectors
emphasizes its small modes; Chebyshev filtering suppresses large modes using
sparse products. The latter is the paper's practical construction, combined
with a sketched tentative prolongator.

Walk through the diagram: build the inverse sketch or filtered sketch once, retain Z, update
the coarse matrix for each new operator, and solve. Only the expensive basis
construction is amortized; first-level factors and coarse matrices are
refreshed. Monitoring iteration growth can motivate a future basis refresh,
but the reported 100-state run never refreshes the basis.

## 7. Broader evidence

Explain the GP axes before comparing curves. The cached CCPP experiment
optimizes ARD lengthscales and variances and solves nine RHS per state. It is
a separate dense-SPD example that recycles large modes. The fresh and recycled
curves are independent optimizer trajectories, with similar final model
quality; they are not a replay on one identical trajectory.

The SPDE table averages each geometry's coefficient-case means with equal
weight. Our method has the lowest mean in 11 of 13 cases, not every case.
AMG wins Koch fjord flooding and NACA pressure-side switching. Lower iteration
counts do not automatically imply lower runtime; the backup GP runtime table
shows this distinction.

## 8. Limitations

Small-mode construction remains expensive and useful recycling depends on
how the relevant subspace changes. The experiments establish behavior in the
tested settings, not a universal complexity or speedup guarantee. The
presented formulation uses SPD operators. End with the practical message:
recycle the spectral information that survives matrix changes.

## Backup slides

Use the full table for case-specific questions, the 600-state trace for
long-term recycling, and the capture/residual plots for construction quality.
The residual sweep is nonmonotonic at high degrees; those measurements are
retained without smoothing. GP spectral plots use ideal current-eigenspace
deflation, not the actual recycled basis. The three diffusivity snapshots
share a fixed color scale. GIF playback runs forward and backward, with its
time/state labels following the displayed data.
