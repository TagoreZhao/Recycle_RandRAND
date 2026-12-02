# STAT 527 presentation

- [Presentation PDF](01-uiuc-theme.pdf): eight main slides, followed by references and seven backup slides.
- [Animated Beamer PDF](01-uiuc-theme-animated.pdf): native vector slide text with embedded PDF animations; use desktop Adobe Reader.
- [Animated browser presentation](01-uiuc-theme-browser.html): single portable HTML file; Chrome playback and full-screen navigation verified.
- [Animated PowerPoint](01-uiuc-theme.pptx): all 16 slides with three embedded GIFs; exact LaTeX appearance.
- [Overleaf collaboration ZIP](01-uiuc-theme-overleaf.zip): source and all referenced figures/table inputs.
- [Slide-ready animation ZIP](01-uiuc-theme-animations.zip): replacement GIFs and Google Slides instructions.
- [LaTeX source](01-uiuc-theme.tex), adapted from the supplied UIUC template.
- [Animation preview](animation-preview.html): three GIFs with still-image and frame controls.
- [Presenter notes and timing](presenter-notes.md): ten-minute speaking outline.
- [Text-first draft](build/text-draft.pdf), compiled before figures were generated.

## Files kept in Git

Git keeps the LaTeX source, supplied paper/outline, generation and export code,
required static figures, the three active GIFs plus the archived portfolio GIF,
playback metadata, and compact
provenance/review records. Large `Code/<figure>/data/` caches, LaTeX build files,
exported PDF/PowerPoint/ZIP/HTML presentations, copied animation intermediates,
and review screenshots are ignored. The existing local caches and deliverables
are retained on disk.

From a fresh clone, export the presentation using the committed figures/GIFs;
no numerical experiment is needed. From this `report/` directory, with the
dependencies in `Code/powerpoint/requirements.txt` and LaTeX installed:

```bash
python Code/build.py
python Code/powerpoint/build.py
python Code/build.py --animated
```

The PowerPoint exporter refreshes native animation frames and the portable
browser deck from the committed GIFs on every build. It then creates the Overleaf
and animation ZIPs. For numerical plot regeneration, restore the ignored
`Code/<figure>/data/` folders from the local caches or their recorded source
locations; the per-figure READMEs and `inputs.json` files describe the inputs.

## PowerPoint, Google Slides, and Overleaf

For presenting in Chrome, open `01-uiuc-theme-browser.html` and click Present
full screen; use the arrow keys to move between slides. It contains vector
outlines exported from the PDF and three separate GIF overlays. All resources
are embedded, so it works offline. Actual motion in each GIF was verified in
Chrome, alongside all 16 layouts, full screen, and navigation.

The native animated PDF is a separate file, `01-uiuc-theme-animated.pdf`.
It embeds cached PNG animation frames and JavaScript-driven PDF widgets while
keeping Beamer text and equations as native PDF content. Open it in desktop
Adobe Reader. Chrome's built-in PDF viewer and macOS Preview do not play these
widgets. The ordinary `01-uiuc-theme.pdf` remains the static version.
Viewer support is documented by [the animate package](https://ctan.org/pkg/animate).
Preparation code, copied caches and browser review evidence are in
[Code/beamer_animation](Code/beamer_animation/README.md).

The PowerPoint preserves the PDF artwork at 2560×1440 per slide. Text and
equations are images; edit them in the LaTeX source. The GIFs are separate
picture objects: PDE solution and GP covariance on slide 2,
and latitude diffusivity on slide 4. The diffusivity caption is time-independent
so it also describes animation playback.

Upload the `.pptx` to Google Drive, open it with Google Slides, and check
Slideshow playback. If a GIF imports as a still, replace that image using
the matching GIF from the animation ZIP. See [Google Slides instructions](GOOGLE-SLIDES.md).
Google Slides playback has not been verified in a connected Google account.

For Overleaf, choose New Project → Upload Project and select the Overleaf ZIP.
Set `01-uiuc-theme.tex` as the main document for the static PDF, or
`01-uiuc-theme-animated.tex` for the animated PDF, and use pdfLaTeX. The ZIP
contains all files needed for both versions, with references and notes.
The numerical caches stay in this repository for reproduction. After editing
on Overleaf, update the local source/PDF and rebuild the PowerPoint to propagate
changes. Conversion code, copied inputs, and package hashes are in
[Code/powerpoint](Code/powerpoint/README.md); [cropped GIF preview](assets/powerpoint/preview.html).

## Figures and animations

Each output has matching `Code/<plot_id>/` and `assets/<plot_id>/` folders.
Every code folder contains copied numerical caches, original routines,
the complete adapted Python renderer, its input hashes, and regeneration
instructions. Original benchmark measurements were preserved. The revisions
add one solution-only PDE realization and one current-operator spectrum
diagnostic. GP training, portfolio optimization and solver comparisons were
not rerun. Ordinary regeneration reads the included caches.

| Identifier | Inputs / purpose |
|---|---|
| `latitude_banding` | Saved production sphere mesh and original coefficient formula; GIF, numbered frames, and snapshots. |
| `sphere_mesh` | Saved 7446-node mesh, darker edges, and a marked zoom inset showing original triangles. |
| `pde_solution` | New seeded solution-only realization; replaces the background diffusivity image. |
| `pde_spectrum` | Full spectra of the actual PDE and randomized deflated operators; both tails targeted. |
| `gp_animation` | CCPP observations, saved train split/statistics, and ARD optimizer states; 120-point covariance submatrix. |
| `portfolio_animation` | Archived previous application example, unused in current slides; captured 512-stock ADMM states and signed physical weights. |
| `contrast`, `mesh_refinement` | Saved MATLAB ablation caches and individual iteration CSVs. |
| `case_iterations`, `long_time` | Saved latitude-banding iteration traces: 99 and 599 solves. |
| `gp_iterations` | CCPP solve histories and measured setup/solve totals. |
| `spde_table` | Paper summary caches for all 13 geometry/coefficient cases. |
| `subspace_quality` | Saved projection-residual/capture measurements; separate readable capture and residual slides. |
| `gp_spectrum` | Saved GP spectral diagnostics for ideal current-subspace deflation. |
| `spectrum_illustration` | Previous analytic schematic retained for tracing the initial draft; unused in revised slides. |

The legacy subspace-quality cache has no original report renderer beside it.
Matching-schema precursor routines are preserved for reference; the new
renderer reproduces the copied measurements directly, without recomputing
the subspaces or replacing the legacy per-eigenvector metric.

## GIF delivery

The ordinary PDF contains representative stills. GIFs are separate files:

- [Latitude banding](assets/latitude_banding/animation.gif)
- [PDE solution](assets/pde_solution/animation.gif)
- [GP covariance](assets/gp_animation/animation.gif)

The [previous portfolio animation](assets/portfolio_animation/animation.gif)
and its generation code remain archived for traceability; it is not included
in the current slides or export packages.

Each animation uses a fixed camera/axes/color scale and a labeled time or
state. Playback runs forward and backward to avoid an abrupt reset; this
does not assert that the physical trajectory is periodic. All distinct
forward frames and playback order are saved. Background posters crop away labels for application context;
full annotated posters and GIFs retain their scales and state labels.
The solution uses a fixed symmetric log color scale, labeled on its colorbar,
to show small and large signed fluctuations. No frame-dependent scaling or
invented temporal interpolation is used.

## Scientific distinctions in the revisions

Slide 2 connects the course's OLS, ridge and multicollinearity topics to linear
systems. A regularization sweep solves `(X^T X + lambda_j I) beta_j = X^T y`.
For a fixed design matrix and response, these systems share eigenvectors and
the right-hand side. OLS (`lambda_j=0`) is SPD with full column rank; ridge
(`lambda_j>0`) is SPD even when the design is rank deficient. Multicollinearity
can make the unregularized Gram matrix ill-conditioned. Shared subspaces
motivate potential recycling benefits; no regression speedup was measured.
The slide uses a native LaTeX formulation panel, with no new plot or experiment.

The slides use the traditional textbook convention: the preconditioner is
an SPD matrix `P_j` approximating `A_j`, and the applied inverse action is
`P_j^(-1)`. The symmetric system is `P_j^(-1/2) A_j P_j^(-1/2)`.
On page 6, `P_j^(-1)=R_j^(-T) E_{tau,j} R_j^(-1)`. The supplied paper
names that inverse action `P_j`; the slide notation represents the same
method and computed spectra.

The solution animation is a new PCG64 realization (seed 20261201), not the
original benchmark trajectory. All states, noise increments, parameters and
source routines are included. The original MATLAB solver did not save its
solution array, and no suitable sphere trajectory was found in the allowed
repositories.

The spectrum illustration uses the same saved mesh at t=1. Available extreme
eigenpair caches failed compatibility checks against this operator and were
retained as provenance. Both full 7446-value spectra were computed. Actual
randomized range construction sketches A and inverse actions, with 500
columns per tail and four orthogonalized power rounds. It targets both tails;
the paper's two-level method targets small modes after Incomplete Cholesky.
Conditioning changes from about 72779 to 30.7. Upper-tail trimming is modest,
while the lower tail improves substantially.

In the contrast sweep, diffusivity limits scale as C^(-1/2) and C^(1/2).
Consecutive matrix differences therefore scale with sqrt(C)-1/sqrt(C), which
explains the left caption on page 5. The realized max/min need not equal C.

On quasi-uniform meshes with fixed geometry and bounded positive diffusivity,
mass conditioning is bounded and stiffness scales as h^(-2) relative to mass.
Thus A=M+dt*K has conditioning bound O(1+dt*h^(-2)); at fixed dt this becomes
O(h^(-2)). On a two-dimensional surface, n=O(h^(-2)). Contrast and mesh
irregularity affect the constants; preconditioned operators need not have
the same growth. Sources: Kamenski et al. (2014) and Huang et al. (2021).
Compact author-year citations appear in the slides; full metadata is saved in
[references.bib](references.bib).

## Regenerate

Use a Python environment with the versions in `Code/requirements.txt`.
The completed build used Python 3.13 and the existing RandRAND plotting
environment. Regeneration requires only this report directory and Python
dependencies; the three source repositories are not required.

```bash
python Code/render_all.py --jobs 4
python Code/build.py
python Code/verify_cached_data.py
```

To regenerate the animated PDF and portable browser presentation after updating
the static PDF and slide-ready GIFs:

```bash
python Code/beamer_animation/build.py
python Code/build.py --animated
```

Each figure can also be regenerated independently:

```bash
python Code/latitude_banding/render.py
```

For PDF review, install `Code/review-requirements.txt`, then run:

```bash
python Code/review_pdf.py
```

The original text-first stage can be reproduced with
`python Code/build.py --text-only`. `Code/prepare_inputs.py` records the initial
cache collection and added figure inputs, and needs the original repositories; it is not part of
ordinary regeneration. The original supplied template is preserved in
`Code/uiuc_template_original.tex`.

To recreate only the new computation caches if they are missing:

```bash
OPENBLAS_NUM_THREADS=2 python Code/pde_solution/generate.py
OPENBLAS_NUM_THREADS=8 python Code/pde_spectrum/generate.py
```

Both reuse their caches when present. Generation source and settings are
saved beside copied inputs; rendering is a separate command.

## Design and review

Design follows Penn State's
[assertion–evidence guidelines](https://www.writing.engr.psu.edu/guidelines_AE_slides.pdf)
and MIT's
[technical presentation](https://mitcommlab.mit.edu/meche/commkit/technical-presentation/)
and [slide design](https://mitcommlab.mit.edu/aeroastro/commkit/slide-design/)
guidance, consulted December 1, 2026.

Each main slide has one message, a short headline, and visual evidence.
Plot labels and legends are adapted for projection; color is supplemented
by distinct line styles. Full tables and diagnostics are placed in backup
slides. Native Beamer page dimensions are smaller than PowerPoint's, so raw
point sizes are evaluated at final placement rather than compared directly.

The review directory contains every rendered PDF page, animation storyboards,
layout and numerical audits, and a figure manifest. Visual review corrected
table flow, a Beamer subtitle parsing issue, chart sizing, and a GP spectral
axis that initially enlarged roundoff-sized noise-floor differences. The
text draft records the text-first layout. The revisions also correct case-study
overflow, add citation spacing, replace the spectrum schematic, and add mesh
detail and a separate solution animation.
