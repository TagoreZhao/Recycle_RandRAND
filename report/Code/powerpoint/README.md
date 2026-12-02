# PowerPoint conversion and collaboration packages

This folder converts the reviewed Beamer PDF into a `.pptx` without changing
the slide layout. Each slide has a 2560×1440 image of its artwork; three GIFs
replace the original posters as separate PowerPoint picture objects.
All 16 slides have speaker notes. Text and equations are edited in LaTeX.

## Regeneration

From the repository root, use a Python environment with `requirements.txt`:

```bash
python -m pip install -r report/Code/powerpoint/requirements.txt
python report/Code/build.py
python report/Code/powerpoint/build.py
python report/Code/powerpoint/review.py
```

The last command also needs `latexmk` and pdfLaTeX. It compiles the Overleaf
ZIP in a fresh temporary folder and compares all pages to the local PDF.
On every build, the builder refreshes native animation frame inputs and the
browser deck from the committed GIFs before packaging Overleaf. This propagates
source edits and removes obsolete animation entries from all exports.
The completed build used `/tmp/recycle-pptx-env/bin/python`; this temporary
environment is not required when regenerating elsewhere.

Outputs:

- `report/01-uiuc-theme.pptx`
- `report/01-uiuc-theme-overleaf.zip`
- `report/01-uiuc-theme-animations.zip`
- `report/assets/powerpoint/`: cropped GIFs, slide artwork, and a manifest
- `report/review/powerpoint/`: package audit, slide previews, animation
  storyboards, and Overleaf compilation evidence

## Traceability

`data/` contains copies of the input PDF, source, presenter notes, and original
GIFs, posters and animation metadata. `inputs.json` records their paths and
hashes. The three crop boxes exactly match the corresponding poster crops in
the existing figure renderers. The conversion matches decoded poster pixels
to PDF image objects before determining placement, rather than hardcoding
positions. The three active figure folders still contain the numerical data
and code used to generate these cached GIFs.

Every cropped frame retains its original RGB colors, playback duration, and
loop setting. Identical adjacent crops are merged when saving the GIF;
their durations are combined, preserving the pixel sequence over time.
The review independently compares these pixel/duration sequences.

Slide 2's right column contains native LaTeX OLS/ridge formulations and a
regularization-sweep connection to recycling. It has no animation overlay.
The archived portfolio assets remain in their original figure folder and
are excluded from the current PowerPoint and ZIP packages.

The Overleaf ZIP contains only the main source, referenced images and table
inputs, references, notes, and its upload guide. It does not need the large
experiment caches, original repositories, or local absolute paths.

## Google Slides

See `report/GOOGLE-SLIDES.md`. The PPTX embeds the GIF bytes rather than
linking to local files. If Google Slides converts one to a still, replace
that image using the matching GIF from the animation ZIP; its crop and
aspect ratio already match the slide slot.

Slide previews are reconstructed from the actual packaged images and shape
coordinates. They are not screenshots of Microsoft PowerPoint or Google
Slides. Google Slides import/playback was not verified in a connected account.
The packages remain local; they have not been uploaded or published.
