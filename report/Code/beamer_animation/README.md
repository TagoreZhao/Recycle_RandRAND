# Animated Beamer PDF and vector browser presentation

The normal PDF contains still posters. `01-uiuc-theme-animated.tex` compiles
the same Beamer layout with three `animate` widgets in the existing image slots.
The animation frames are lossless crops of the original cached GIFs, with their
existing forward/reverse playback order and timing. Text and equations remain
native PDF vector content.

```bash
python report/Code/beamer_animation/build.py
python report/Code/build.py --animated
```

Python needs PyMuPDF and Pillow. PDF compilation needs `latexmk`, pdfLaTeX,
and the `animate` package. The builder uses the checked slide-ready GIFs under
`assets/powerpoint/` for its browser export. If they need regeneration, run
`Code/powerpoint/build.py` first.

## Viewing

- `report/01-uiuc-theme-animated.pdf`: open in desktop Adobe Acrobat Reader.
  Its embedded PDF animation scripts require a compatible PDF viewer.
- Chrome's built-in PDF viewer and macOS Preview do not play `animate` PDF
  widgets. A displayed still in those viewers does not demonstrate playback.
- `report/01-uiuc-theme-browser.html`: open directly in Chrome, Safari, or
  another modern browser. Use the arrow keys and Present full screen.
  This single file embeds all resources and needs no server or network.
  Chrome playback is checked with browser screenshots at distinct times.

The browser slides use SVG paths exported from the original PDF. Text and
equations are vector outlines rather than screenshots. Existing raster plots
remain raster plots. Each GIF is a separate overlay at the original location.
Unique SVG IDs prevent glyph/clip references from crossing between slides.
Two decorative soft-shadow paths are omitted from the SVG export to avoid
black mask artifacts around the title card and limitations block. All text,
equations, figures and their placement are retained.

`data/` copies the input PDF, GIFs, poster images and playback metadata.
`inputs.json` records their hashes. Generated PNG frames, SVG slides, animation
configuration and manifest are in `report/assets/beamer_animation/`.
The original figure folders retain the numerical caches and generation code.

Viewer guidance: https://ctan.org/pkg/animate

## Playback verification

`review_browser.py` needs Playwright and an installed Chromium binary in
addition to the rendering requirements. Run it after building both outputs:

```bash
python report/Code/beamer_animation/review_browser.py
```

It checks all 16 browser slides offline, SVG ID uniqueness, full-screen mode,
arrow-key navigation, and screenshots of each GIF at different times. It also
checks PDF page count, native vector text, three animation labels, and embedded
JavaScript actions. Desktop Adobe Reader playback has not been directly tested
on this Linux workspace; Chrome browser-deck playback has been tested.
Evidence and actual browser screenshots are in `report/review/beamer_animation/`.
