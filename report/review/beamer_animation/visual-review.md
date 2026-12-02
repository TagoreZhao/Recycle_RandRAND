# Native animated PDF and browser playback review

The earlier standard PDF contained static posters. The new animated PDF is
compiled from the same Beamer source with the `animate` package. It embeds 234
losslessly cropped PNG frames and PDF animation scripts on slides 2 and 4.
All 16 pages retain the same native text as the static PDF. Compilation is
clean, with no LaTeX warnings or overfull/underfull boxes.

Chrome's built-in PDF viewer and macOS Preview do not play these PDF widgets.
Desktop Adobe Reader is the intended animated-PDF viewer; its playback was
not directly tested on this Linux workspace. MuPDF cannot create appearances
for the animation package's hidden Screen annotations, so it was used only
to inspect PDF text and embedded objects, not to certify animation playback.

The portable browser presentation exports the original PDF's paths to SVG
and uses separate GIF overlays. Its slide text and equations are vector
outlines, not slide screenshots. Existing bitmap figures remain bitmap
figures. All resources are embedded in a single HTML file.

Actual Chrome checks passed for all 16 slides while offline, global SVG ID
uniqueness, full-screen mode, arrow-key navigation, and motion in each of the
three GIFs. Screenshots captured at different times have changed image pixels
for the PDE solution, GP covariance, and latitude banding.
The initial application slide and the later latitude-band slide were inspected
at full size. Main and backup browser screenshots were also inspected as
montages; equations, citations, mesh detail, captions and plot legends remain
separated and legible.
Removed two decorative shadow paths from the browser SVG export after visual
inspection found black soft-mask edges on the title card and limitations
block. The native PDFs retain their original theme; browser text and content
are unaffected by this correction.

The Overleaf ZIP was expanded to include the animated entrypoint, configuration
and all PNG frame inputs. Both PDF variants compile in an isolated directory.
No experiment was rerun; all animations use the existing cached sequences.

Evidence: `playback-review.json`, `chrome-slide-01.png` through
`chrome-slide-16.png`, full-screen screenshots, three pairs of actual GIF
screenshots, and the main/backup montages. Code, input and frame hashes are
recorded under `report/Code/beamer_animation/` and its asset manifest.

Slide 2 now replaces the portfolio animation with native OLS/ridge equations,
the normal equations, and brief multicollinearity and regularization-sweep
captions. The original takeaway is preserved verbatim. Its full-size browser
and PDF views were inspected; equations, underbrace labels, captions, solver
sections and citation remain separated. No regression experiment was run.
