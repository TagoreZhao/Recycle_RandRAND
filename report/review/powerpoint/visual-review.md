# Animated PowerPoint and Overleaf review

## PowerPoint

The delivered file has 16 slides at 16:9, with slide artwork rendered at
2560×1440. Four ordinary GIF image parts are embedded in the package rather
than linked to local files. The application slide has three animations; the
diffusion case-study slide has latitude banding. Every slide includes notes.

Visually inspected the reconstructed main and backup slide montages, all
16 slide layouts, six animation samples each for slides 2 and 5, and full-size
views of both animated slides. Headlines, captions, equations, citations,
tables and plot legends retain the reviewed PDF layout. The mesh inset remains
visible. The animated image bounds preserve the poster layout and leave the
surrounding text clear. The latitude caption now says “Time-varying diffusivity”
instead of assigning a fixed time to an animated sequence.

These previews are composited from the actual PPTX picture parts and shape
coordinates. Microsoft PowerPoint and Google Slides were not used as renderers.
Actual Google Slides import/playback has not been checked in a connected account.
The separate animation ZIP supplies correctly cropped replacement GIFs if an
import produces a still image; its instructions identify each slide and position.

## Media verification

The package audit parses every XML/relationship part, verifies all targets,
checks that there are no external links, checks four multiframe GIFs, and checks
all picture bounds and speaker notes. Embedded image hashes match the produced
assets. Every decoded cropped RGB frame and its playback duration match the
source animation timeline. Adjacent portfolio frames that become identical
after cropping are combined without shortening their total playback time.
No numerical experiment was rerun for this conversion.

## Overleaf

The Overleaf ZIP contains 24 files: the main LaTeX source, all referenced figures
and table inputs, bibliography metadata, presenter notes, and an upload guide.
It uses the original relative asset paths and pdfLaTeX. It excludes the compiled
output and experiment caches.

Extracted the ZIP into a fresh temporary folder and compiled it with latexmk.
The compilation is clean: no warnings, overfull boxes or underfull boxes.
All 16 pages have the same text, dimensions and rendered pixels as the current
local PDF. The animation ZIP was also checked against the embedded GIF assets.

Evidence: `package-review.json`, `overleaf-review.json`, the compilation output,
the two slide montages, animation storyboards, and individual slide previews in
this directory. Input, source-code, dependency and output hashes are recorded
under `report/Code/powerpoint/` and `report/assets/powerpoint/manifest.json`.
