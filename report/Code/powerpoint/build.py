#!/usr/bin/env python3
"""Preserve the Beamer artwork, embed GIFs, and package Overleaf sources.

Run from any directory. Numerical experiments and plot rendering are separate.
Inputs copied to data/ make the PowerPoint conversion independently traceable.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

import fitz
from PIL import Image
from pptx import Presentation
from pptx.util import Inches


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = HERE / "data"
ASSETS = ROOT / "assets" / "powerpoint"
REVIEW = ROOT / "review" / "powerpoint"
SIZE = (2560, 1440)
ANIMATIONS = {
    "pde_solution": {"slide": 2, "crop": (65, 55, 605, 535),
                     "label": "PDE solution", "position": "left"},
    "gp_animation": {"slide": 2, "crop": (138, 45, 591, 490),
                     "label": "GP covariance", "position": "middle"},
    "portfolio_animation": {"slide": 2, "crop": (65, 65, 613, 489),
                            "label": "Portfolio weights", "position": "right"},
    "latitude_banding": {"slide": 5, "crop": (65, 55, 605, 535),
                         "label": "Latitude diffusivity", "position": "middle"},
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def collect_inputs() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    files = {
        ROOT / "01-uiuc-theme.pdf": DATA / "source.pdf",
        ROOT / "01-uiuc-theme.tex": DATA / "source.tex",
        ROOT / "presenter-notes.md": DATA / "presenter-notes.md",
    }
    for name in ANIMATIONS:
        for filename in ("animation.gif", "animation.json", "background_poster.png"):
            files[ROOT / "assets" / name / filename] = DATA / name / filename
    records = {}
    for source, target in files.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        records[str(target.relative_to(HERE))] = {
            "source": str(source.relative_to(ROOT)), "sha256": digest(target),
        }
    write_json(HERE / "inputs.json", records)
    return records


def crop_gif(name: str, config: dict) -> dict:
    source = DATA / name / "animation.gif"
    destination = ASSETS / f"{name}.gif"
    frames, durations = [], []
    with Image.open(source) as gif:
        loop = gif.info.get("loop", 0)
        frame_count = gif.n_frames
        for index in range(frame_count):
            gif.seek(index)
            cropped = gif.convert("RGB").crop(config["crop"])
            # An existing GIF frame has at most 256 colors. Building its exact
            # palette avoids Pillow's approximate palette lookup (RGB rounding).
            encoded = cropped.quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                       dither=Image.Dither.NONE)
            if encoded.convert("RGB").tobytes() != cropped.tobytes():
                raise ValueError(f"Lossy GIF crop: {name}, frame {index}")
            frames.append(encoded)
            durations.append(gif.info["duration"])
    frames[0].save(destination, save_all=True, append_images=frames[1:],
                   duration=durations, loop=loop, disposal=2, optimize=False)
    # Saving may merge identical adjacent crops. This preserves their total time.
    with Image.open(destination) as gif:
        output_count = gif.n_frames
        output_durations = []
        for index in range(output_count):
            gif.seek(index)
            output_durations.append(gif.info["duration"])
    return {
        "slide": config["slide"], "label": config["label"],
        "position": config["position"], "crop_px": list(config["crop"]),
        "input_sha256": digest(source), "output_sha256": digest(destination),
        "input_frames": frame_count, "output_frames": output_count,
        "input_durations_ms": durations, "output_durations_ms": output_durations,
        "duration_ms": sum(durations), "loop": loop,
        "size_px": list(frames[0].size),
    }


def poster_rectangle(document: fitz.Document, name: str, config: dict) -> tuple:
    """Locate the exact embedded poster by decoded pixels, not guessed coordinates."""
    with Image.open(DATA / name / "background_poster.png") as image:
        expected = image.convert("RGB")
        size, pixels = expected.size, expected.tobytes()
    page = document[config["slide"] - 1]
    matches = []
    for image in page.get_image_info(xrefs=True):
        if (image["width"], image["height"]) != size:
            continue
        extracted = document.extract_image(image["xref"])
        with Image.open(io.BytesIO(extracted["image"])) as embedded:
            if embedded.convert("RGB").tobytes() == pixels:
                matches.append((image["xref"], fitz.Rect(image["bbox"])))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name} poster, found {len(matches)}")
    return matches[0]


def notes_for_slides() -> dict[int, str]:
    text = (DATA / "presenter-notes.md").read_text(encoding="utf-8")
    sections = list(re.finditer(r"^## ([1-8])\. (.+)$", text, re.MULTILINE))
    notes = {}
    for index, match in enumerate(sections):
        end = sections[index + 1].start() if index + 1 < len(sections) else text.index("## Backup slides")
        notes[int(match.group(1))] = text[match.end():end].strip()
    return notes


def build_presentation(inputs: dict) -> dict:
    ASSETS.mkdir(parents=True, exist_ok=True)
    REVIEW.mkdir(parents=True, exist_ok=True)
    animations = {name: crop_gif(name, config) for name, config in ANIMATIONS.items()}
    presentation = Presentation()
    presentation.slide_width = Inches(40 / 3)
    presentation.slide_height = Inches(7.5)
    presentation.core_properties.title = "Recycled Randomized Range Deflation for Time-Varying Linear Systems"
    presentation.core_properties.author = "Songlin Zhao, Steven(Zeyue) Yin, Emily(Xinyan) Deng, Holly(Wenjie) Lan"
    presentation.core_properties.subject = "STAT 527 course project; UIUC Beamer artwork with embedded animated GIFs"
    presentation.core_properties.keywords = "RandRAND, recycled preconditioning, SPD, animated GIF"
    notes = notes_for_slides()
    document = fitz.open(DATA / "source.pdf")
    if len(document) != 16:
        raise ValueError("The reviewed source deck must contain 16 pages")
    placements = {}
    for name, config in ANIMATIONS.items():
        xref, rectangle = poster_rectangle(document, name, config)
        placements[name] = rectangle
        animations[name]["rectangle_pdf_pt"] = list(rectangle)
        # Remove the static poster from an in-memory copy; GIFs replace these slots.
        white = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 1, 1), False)
        white.clear_with(255)
        document[config["slide"] - 1].replace_image(xref, pixmap=white)
    pages = []
    for number, page in enumerate(document, 1):
        scale = SIZE[0] / page.rect.width
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        artwork = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        if artwork.size != SIZE:
            artwork = artwork.resize(SIZE, Image.Resampling.LANCZOS)
        path = ASSETS / f"slide-{number:02d}.png"
        artwork.save(path)
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        background = slide.shapes.add_picture(str(path), 0, 0,
                                              width=presentation.slide_width,
                                              height=presentation.slide_height)
        background.name = f"Slide {number:02d} artwork"
        background._element.nvPicPr.cNvPr.set("descr", page.get_text().strip())
        embedded = []
        for name, config in ANIMATIONS.items():
            if config["slide"] != number:
                continue
            rect = placements[name]
            x = round(rect.x0 / page.rect.width * presentation.slide_width)
            y = round(rect.y0 / page.rect.height * presentation.slide_height)
            width = round(rect.width / page.rect.width * presentation.slide_width)
            height = round(rect.height / page.rect.height * presentation.slide_height)
            picture = slide.shapes.add_picture(str(ASSETS / f"{name}.gif"), x, y, width, height)
            picture.name = f"Animated {config['label']}"
            picture._element.nvPicPr.cNvPr.set(
                "descr", f"{config['label']}. Fixed plot scale; forward then reverse playback."
            )
            animations[name]["rectangle_emu"] = [x, y, width, height]
            embedded.append(name)
        speaker_notes = notes.get(number, "Reference/backup slide.\n\n" + page.get_text().strip())
        if embedded:
            speaker_notes += "\n\nEmbedded GIFs: " + ", ".join(embedded) + "."
            speaker_notes += "\nThe slide artwork is fixed; edit wording in the LaTeX source and rebuild."
        slide.notes_slide.notes_text_frame.text = speaker_notes
        pages.append({"slide": number, "artwork_sha256": digest(path),
                      "animations": embedded, "notes_characters": len(speaker_notes)})
    document.close()
    destination = ROOT / "01-uiuc-theme.pptx"
    presentation.save(destination)
    manifest = {
        "format": "pptx", "slides": len(presentation.slides), "slide_size_px": list(SIZE),
        "slide_size_emu": [presentation.slide_width, presentation.slide_height],
        "pptx_sha256": digest(destination), "inputs": inputs, "animations": animations,
        "code_sha256": {path.name: digest(path) for path in sorted(HERE.glob("*.py"))},
        "dependencies": {name: version(name) for name in ("python-pptx", "PyMuPDF", "Pillow")},
        "pages": pages, "numerical_experiments_rerun": 0,
        "backgrounds": "PDF artwork with static animation posters removed",
        "google_slides_playback_verified": False,
    }
    write_json(HERE / "audit.json", manifest)
    write_json(ASSETS / "manifest.json", manifest)
    return manifest


def latex_dependencies() -> set[Path]:
    """Follow this deck's literal includes and plot slots, retaining relative paths."""
    pending = [Path("01-uiuc-theme.tex")]
    found = set()
    while pending:
        relative = pending.pop()
        if relative in found:
            continue
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        found.add(relative)
        if path.suffix != ".tex":
            continue
        text = path.read_text(encoding="utf-8")
        graphics = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)
        plots = ["assets/" + item for item in re.findall(r"\\plot\{([^}]+)\}", text)]
        includes = re.findall(r"\\input\{([^}]+)\}", text)
        for item in graphics + plots + includes:
            if "#" not in item:
                pending.append(Path(item))
    return found


def write_zip(destination: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, contents in sorted(files.items()):
            # Stable names, timestamps, and permissions make reruns easy to compare.
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, contents)


def package_overleaf() -> dict:
    # A fresh clone omits generated frame inputs. Recreate them from committed
    # GIFs after the PowerPoint crop step, before collecting LaTeX dependencies.
    animated_source = ROOT / "01-uiuc-theme-animated.tex"
    animation_assets = ROOT / "assets" / "beamer_animation"
    if animated_source.is_file():
        required = [animation_assets / "config.tex"]
        for name in ANIMATIONS:
            metadata = json.loads((ROOT / "assets" / name / "animation.json").read_text())
            required.extend(animation_assets / name / f"frame_{index:03d}.png"
                            for index in range(len(metadata["order"])))
        if not all(path.is_file() for path in required):
            subprocess.run([sys.executable, str(ROOT / "Code" / "beamer_animation" / "build.py")], check=True)
    dependencies = latex_dependencies() | {Path("references.bib"), Path("presenter-notes.md")}
    if (ROOT / "01-uiuc-theme-animated.tex").is_file():
        dependencies.add(Path("01-uiuc-theme-animated.tex"))
        dependencies.update(path.relative_to(ROOT) for path in
                            (ROOT / "assets" / "beamer_animation").glob("*/frame_*.png"))
    files = {str(path): (ROOT / path).read_bytes() for path in dependencies}
    files["README-OVERLEAF.txt"] = (
        "STAT 527 presentation — Overleaf collaboration\n\n"
        "1. Choose New Project > Upload Project and select this ZIP.\n"
        "2. Set the main document to 01-uiuc-theme.tex and the compiler to pdfLaTeX.\n"
        "3. Recompile. All 16 slides and their referenced assets are included.\n"
        "4. Edit the .tex source to collaborate; keep the assets/ paths unchanged.\n\n"
        "For an animated PDF, set 01-uiuc-theme-animated.tex as the main document.\n"
        "Its PNG frame inputs and animation configuration are also included.\n"
        "Open the animated PDF in desktop Adobe Reader; Chrome's built-in PDF\n"
        "viewer and macOS Preview do not play these animation widgets.\n"
        "For direct Chrome playback, use the separate 01-uiuc-theme-browser.html.\n"
        "GIF playback is also provided in 01-uiuc-theme.pptx.\n"
        "After editing on Overleaf, download the project source and compiled PDF,\n"
        "update the local report files, and rerun Code/powerpoint/build.py.\n"
        "Plot-generation code and numerical caches remain in the local report/Code\n"
        "folders; they are not needed for LaTeX compilation.\n\n"
        "Overleaf upload guidance:\n"
        "https://docs.overleaf.com/managing-projects-and-files/uploading-a-project\n"
    ).encode("utf-8")
    destination = ROOT / "01-uiuc-theme-overleaf.zip"
    write_zip(destination, files)
    result = {"filename": destination.name, "sha256": digest(destination),
              "bytes": destination.stat().st_size,
              "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}}
    write_json(HERE / "overleaf-manifest.json", result)
    return result


def package_animations(manifest: dict) -> dict:
    instructions = """# Animated presentation in Google Slides

1. Upload `01-uiuc-theme.pptx` to Google Drive.
2. Open it with Google Slides. Use File > Save as Google Slides to convert it
   if needed, then start Slideshow and check slides 2 and 5.
3. The PPTX already embeds all four GIFs. If an imported GIF is static, select
   its image and choose Replace image > Upload from computer, then select the
   matching GIF from this ZIP. This preserves the position and size.

| Slide | Position | GIF |
|---|---|---|
| 2 | Left: PDE simulation | pde_solution.gif |
| 2 | Middle: Gaussian processes | gp_animation.gif |
| 2 | Right: Portfolio optimization | portfolio_animation.gif |
| 5 | Middle: Latitude banding | latitude_banding.gif |

The slide artwork is a sharp image. Edit text/equations in the Overleaf LaTeX
project, then rebuild the PDF and PowerPoint to propagate those edits.
Animations loop through the existing saved sequence forward and backward.
The cropped GIFs fit the slide slots; they omit the original full-plot labels.
No new experiment or temporal interpolation is used in this conversion.

Google Slides supports GIF insertion. PowerPoint import can vary, so actual
Google Slides playback must be checked after upload; it was not verified in
a connected Google account during this local build.

Official guidance:
- https://support.google.com/docs/answer/97447?hl=en
- https://support.google.com/docs/answer/9310378?hl=en
"""
    (ROOT / "GOOGLE-SLIDES.md").write_text(instructions, encoding="utf-8")
    files = {f"{name}.gif": (ASSETS / f"{name}.gif").read_bytes() for name in ANIMATIONS}
    files["README.md"] = instructions.encode("utf-8")
    files["placements.json"] = json.dumps(manifest["animations"], indent=2).encode("utf-8")
    previews = []
    for name, config in ANIMATIONS.items():
        previews.append(f'<section><h2>Slide {config["slide"]}: {html.escape(config["label"])}</h2>'
                        f'<img src="{name}.gif" alt="{html.escape(config["label"])}"></section>')
    files["preview.html"] = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Slide-ready GIFs</title>'
        '<style>body{font:16px system-ui;color:#1d2639;max-width:1000px;margin:30px auto}'
        'main{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%}</style>'
        '<h1>Slide-ready animations</h1><p>These GIFs match the PowerPoint image slots.</p>'
        '<main>' + "".join(previews) + '</main></html>'
    ).encode("utf-8")
    (ASSETS / "preview.html").write_bytes(files["preview.html"])
    destination = ROOT / "01-uiuc-theme-animations.zip"
    write_zip(destination, files)
    result = {"filename": destination.name, "sha256": digest(destination),
              "bytes": destination.stat().st_size, "files": sorted(files)}
    write_json(HERE / "animations-manifest.json", result)
    return result


if __name__ == "__main__":
    recorded_inputs = collect_inputs()
    pptx_manifest = build_presentation(recorded_inputs)
    overleaf_manifest = package_overleaf()
    gif_manifest = package_animations(pptx_manifest)
    print(f"Created {pptx_manifest['slides']} slides with {len(pptx_manifest['animations'])} embedded GIFs")
    for path in (ROOT / "01-uiuc-theme.pptx", ROOT / overleaf_manifest["filename"],
                 ROOT / gif_manifest["filename"]):
        print(f"{path.name}: {path.stat().st_size / 1024 / 1024:.2f} MiB")
