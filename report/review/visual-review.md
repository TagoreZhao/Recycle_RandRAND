# Visual review record

The text-only presentation was compiled and inspected before any figures
were generated. The completed deck was rendered at 180 DPI and inspected
page by page, including all reference and backup pages.

Corrections made during review:

- Explicit paragraph breaks after tables and highlighted takeaways.
- Prevented Beamer from treating the first method line as a subtitle.
- Enlarged the sphere and background posters; simplified contextual thumbnails.
- Increased plot labels and shortened solver legends.
- Used landscape figures so their width fits the actual slide placement.
- Split subspace capture and residual diagnostics across two backup slides.
- Shortened the residual-axis label to avoid collision with its legend.
- Used a meaningful fixed range around the GP noise floor rather than enlarging floating-point differences.
- Retained signed portfolio iterates and high-degree nonmonotonic capture measurements.

All four GIFs were decoded and checked for consistent dimensions, playback
order, and timing. Every distinct forward frame was inspected in storyboard
form, with full-size checks of representative endpoints and posters. Reverse
playback repeats these same frames. The local HTML preview provides motion
playback and individual-frame controls for presentation review.

`layout-audit.json` identifies the reviewed PDF and GIF hashes; it checks page
bounds and a clean LaTeX log. `numerical-audit.json` checks copied/source input
hashes and the arithmetic used for curves, covariances, diffusivity fields,
and physical portfolio weights. `figure-manifest.json` records inputs,
renderer hashes, derived data, and every output file.

## Requested revisions, December 1, 2026

- Added all four course-project authors and kept mentor attribution.
- Separated application captions from solver descriptions and added compact
  author-year citations, with full metadata in `references.bib`.
- Replaced the background diffusivity image with a new saved solution-only
  trajectory. Inspected all 45 forward frames and representative full-size
  frames. One labeled symmetric log scale is fixed across the animation.
- Replaced the spectrum schematic with all 7446 eigenvalues of the actual
  current PDE operator and the actual randomized deflated operator. Checked
  labels and legend at slide size. The upper-tail change is modest; the
  lower-tail improvement is retained as measured.
- Added an orange source-region box and zoom inset to the saved mesh. The
  inset shows original triangles and uses a tangent projection.
- Added separate contrast/refinement captions, with the assumptions for the
  FEM conditioning bound and verified literature citations.
- Replaced method parameters with inverse-sketch and Chebyshev-filter
  explanations and aligned the build diagram with these alternatives.
- Corrected an overflowing case-study slide by shortening captions and
  reducing its visual row height. The final source compiles with no warnings,
  overfull boxes, or underfull boxes.
- Rendered and inspected all 16 final PDF pages at 180 DPI, including backups.
  Moved the solution colorbar inward after full-size review to give its
  vertical label a clear right margin.
  Inspected the rerendered latitude-band frames after removing visible
  antialiasing seams. All four GIFs decode with consistent frame dimensions
  and timing; reverse playback repeats reviewed forward frames.

The final numerical audit passes 12 groups, verifies 435 unchanged copied
inputs, independently checks all 99 saved solution equations and their noise
basis, and reconstructs the deflated operator to verify both spectral ends.
No original solver-comparison, GP-training or portfolio benchmark was rerun.

## Page 3 follow-up, December 1, 2026

- Removed the “Goal” heading and retained the eigenvalue-clustering sentence.
- Confirmed the approximate-inverse convention in the paper: the symmetric
  operator is `P^(1/2) A P^(1/2)`. Added the change-of-variables explanation
  to the presenter notes.
- Rebuilt the PDF, refreshed its manifest and layout audit, and visually
  inspected page 3 at 180 DPI. Equations, method names, plot, and citations
  remain legible and separated; the LaTeX log is clean.

## Textbook convention revision, December 1, 2026

- Page 3 now introduces a preconditioner as an SPD matrix `P_j` approximating
  `A_j`, chosen to cluster eigenvalues and reduce the transformed condition
  number. The symmetric matrix and transformed right-hand side/unknown all
  use `P_j^(-1/2)`.
- Page 6 labels the applied two-level action `P_j^(-1)`, consistently with
  the new definition. Presenter notes and README explain the relation to
  the inverse-action notation in the supplied paper.
- Added spacing between the two purpose lines after inspecting the first
  build. Rebuilt the final deck and visually inspected pages 3 and 6 at
  180 DPI; text and equations are separated and legible. The LaTeX log and
  page-bound audit are clean. The computed plots are unaffected by this
  change of notation.

## Animated PowerPoint and Overleaf delivery, December 1, 2026

- Converted all 16 pages to sharp PowerPoint slide artwork, with four embedded
  GIF objects replacing the application and latitude-band posters.
- Replaced the fixed-time diffusivity caption with “Time-varying diffusivity.”
- Checked package relationships, media bytes, all GIF pixels and playback
  intervals, picture bounds, and notes. Inspected reconstructed slide and
  animation previews, including full-size views of pages 2 and 5.
- Compiled the 24-file Overleaf ZIP in a separate temporary directory; all
  pages match the local PDF and the LaTeX log is clean.
- Google Slides playback is not account-verified. A separate animation ZIP
  includes matching GIFs and replacement instructions.
- Detailed evidence and the preview-method limitation are recorded in
  `powerpoint/visual-review.md`.

## Native PDF animation and Chrome playback correction

The default PDF is static. Added a separate animated Beamer entrypoint using
`animate`, and a portable vector browser deck for Chrome. Verified actual
motion in all four browser GIFs, full-screen mode, navigation and all 16 layouts
while offline. The PDF's embedded scripts and native text were checked;
Adobe Reader playback was not directly tested. The Overleaf ZIP includes all
frame inputs and compiles both variants. Detailed evidence and viewer
limitations are in `beamer_animation/visual-review.md`.

## Course connection revision: ridge regularization sweep

Replaced slide 2's portfolio example with native OLS/ridge problem formulation
and normal equations. The captions connect multicollinearity to conditioning
and sweeping the regularization parameter to related linear solves. All
original takeaways are unchanged. Presenter notes explain SPD conditions,
shared eigenvectors, and potential recycling benefits without reporting a
regression benchmark. The citation and references now use Golub & Van Loan
(2013).

Rebuilt static and animated PDFs, browser presentation, PowerPoint and both
ZIP packages. Inspected slide 2 at full size and all 16 slide layouts; the
equations, captions, solver comparison and original takeaway remain separated.
Both LaTeX variants have clean compilation logs. Actual offline Chromium
motion, full-screen mode and navigation passed for the three remaining GIFs.
The PowerPoint package preserves their decoded pixels and playback timing.
Both PDF variants compile from the 259-file Overleaf ZIP in isolation. The
portfolio assets remain archived, outside the current presentation packages.

## Slide order revision

Swapped slides 4 and 5: the diffusion case study now precedes the contrast
and mesh-refinement comparison. Updated presenter-note order, timing and
animation placements. `slide-order-review.json` confirms that every frame's
content, takeaway and rendered body is identical to its previous slide;
only the order and footer numbering change. Both PDF variants and all exports
were rebuilt, with the latitude animation now on slide 4.
