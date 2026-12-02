#!/usr/bin/env python3
"""Check the packaged media, render picture-only slides, and compile the ZIP.

The previews composite the actual images and positions read from the PPTX.
They are not screenshots from PowerPoint or a Google Slides account.
"""
from __future__ import annotations

import hashlib
import io
import json
import posixpath
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import fitz
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from build import ANIMATIONS, ASSETS, DATA, HERE, REVIEW, ROOT, SIZE, digest, write_json


def gif_runs(contents: bytes, crop=None) -> tuple[list, dict]:
    runs = []
    durations = []
    with Image.open(io.BytesIO(contents)) as gif:
        loop = gif.info.get("loop")
        size = gif.size
        count = gif.n_frames
        for index in range(count):
            gif.seek(index)
            image = gif.convert("RGB")
            if crop is not None:
                image = image.crop(crop)
            sha = hashlib.sha256(image.tobytes()).hexdigest()
            duration = gif.info["duration"]
            assert duration > 0
            durations.append(duration)
            if runs and runs[-1][0] == sha:
                runs[-1][1] += duration
            else:
                runs.append([sha, duration])
    return runs, {"frames": count, "size": list(size), "loop": loop,
                  "duration_ms": sum(durations)}


def frame_at(contents: bytes, fraction: float) -> Image.Image:
    with Image.open(io.BytesIO(contents)) as image:
        if image.format != "GIF":
            return image.convert("RGB")
        durations = []
        for index in range(image.n_frames):
            image.seek(index)
            durations.append(image.info["duration"])
        target = min(sum(durations) - 1, int(fraction * sum(durations)))
        elapsed = 0
        for index, duration in enumerate(durations):
            if target < elapsed + duration:
                image.seek(index)
                return image.convert("RGB")
            elapsed += duration
    raise AssertionError("GIF time out of bounds")


def check_package(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        members = set(archive.namelist())
        xml_count = 0
        for name in members:
            if name.endswith((".xml", ".rels")):
                xml = ElementTree.fromstring(archive.read(name))
                xml_count += 1
                if name.endswith(".rels"):
                    parent = posixpath.dirname(posixpath.dirname(name))
                    for relationship in xml:
                        assert relationship.get("TargetMode") != "External", (name, relationship.attrib)
                        target = relationship.attrib["Target"]
                        resolved = (target.lstrip("/") if target.startswith("/")
                                    else posixpath.normpath(posixpath.join(parent, target)))
                        assert resolved in members, (name, target, resolved)
        gif_members = sorted(name for name in members if name.startswith("ppt/media/") and name.endswith(".gif"))
        assert len(gif_members) == len(ANIMATIONS)
        return {"xml_parts_parsed": xml_count, "embedded_gif_parts": gif_members,
                "external_relationships": 0}


def slide_image(presentation: Presentation, slide, fraction: float = 0) -> Image.Image:
    image = Image.new("RGB", SIZE, "white")
    for shape in slide.shapes:
        assert shape.shape_type == MSO_SHAPE_TYPE.PICTURE
        assert not any((shape.crop_left, shape.crop_right, shape.crop_top, shape.crop_bottom))
        tile = frame_at(shape.image.blob, fraction)
        x = round(shape.left / presentation.slide_width * SIZE[0])
        y = round(shape.top / presentation.slide_height * SIZE[1])
        right = round((shape.left + shape.width) / presentation.slide_width * SIZE[0])
        bottom = round((shape.top + shape.height) / presentation.slide_height * SIZE[1])
        tile = tile.resize((right - x, bottom - y), Image.Resampling.LANCZOS)
        image.paste(tile, (x, y))
    return image


def montage(images: list[tuple[str, Image.Image]], path: Path, width=900) -> None:
    height = round(width * 9 / 16)
    sheet = Image.new("RGB", (width * 2, (height + 24) * ((len(images) + 1) // 2)), "#ddd")
    draw = ImageDraw.Draw(sheet)
    for index, (label, image) in enumerate(images):
        x, y = index % 2 * width, index // 2 * (height + 24)
        tile = image.resize((width, height), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y + 24))
        draw.text((x + 8, y + 5), label, fill="black")
    sheet.save(path)


def review_presentation() -> dict:
    path = ROOT / "01-uiuc-theme.pptx"
    manifest = json.loads((HERE / "audit.json").read_text())
    assert digest(path) == manifest["pptx_sha256"]
    package = check_package(path)
    presentation = Presentation(path)
    assert len(presentation.slides) == 16
    assert [presentation.slide_width, presentation.slide_height] == manifest["slide_size_emu"]
    pages, previews, gifs = [], [], {}
    for number, slide in enumerate(presentation.slides, 1):
        assert slide.notes_slide.notes_text_frame.text.strip()
        assert len(slide.shapes) == 1 + sum(config["slide"] == number for config in ANIMATIONS.values())
        assert slide.shapes[0].image.ext == "png"
        assert hashlib.sha256(slide.shapes[0].image.blob).hexdigest() == manifest["pages"][number - 1]["artwork_sha256"]
        assert slide.shapes[0].image.size == SIZE
        for shape in slide.shapes:
            assert shape.left >= 0 and shape.top >= 0
            assert shape.left + shape.width <= presentation.slide_width
            assert shape.top + shape.height <= presentation.slide_height
        for name, config in ANIMATIONS.items():
            if config["slide"] != number:
                continue
            shape = next(item for item in slide.shapes if item.name == f"Animated {config['label']}")
            recorded = manifest["animations"][name]
            assert [shape.left, shape.top, shape.width, shape.height] == recorded["rectangle_emu"]
            assert shape.image.ext == "gif"
            assert hashlib.sha256(shape.image.blob).hexdigest() == recorded["output_sha256"]
            input_runs, before = gif_runs((DATA / name / "animation.gif").read_bytes(), config["crop"])
            output_runs, after = gif_runs(shape.image.blob)
            assert input_runs == output_runs, f"GIF pixels or timings changed: {name}"
            assert before["duration_ms"] == after["duration_ms"]
            assert before["loop"] == after["loop"] == 0
            assert after["frames"] > 1
            gifs[name] = {"source": before, "embedded": after,
                          "cropped_pixels_and_playback_match": True}
            with Image.open(io.BytesIO(shape.image.blob)) as image:
                story = []
                seen = set()
                for index in range(image.n_frames):
                    image.seek(index)
                    tile = image.convert("RGB")
                    sha = hashlib.sha256(tile.tobytes()).hexdigest()
                    if sha not in seen:
                        seen.add(sha)
                        story.append((f"Frame {index + 1}", tile))
            montage(story, REVIEW / f"{name}-frames.png", width=400)
        preview = slide_image(presentation, slide)
        preview.save(REVIEW / f"slide-{number:02d}.png")
        previews.append((f"Slide {number}", preview))
        pages.append({"slide": number, "pictures": len(slide.shapes), "notes_present": True,
                      "pictures_inside_slide": True})
    montage(previews[:8], REVIEW / "main-slides.png")
    montage(previews[8:], REVIEW / "backup-slides.png")
    for number in sorted({config["slide"] for config in ANIMATIONS.values()}):
        sequence = []
        for fraction in (0, .1, .2, .35, .5, .75):
            preview = slide_image(presentation, presentation.slides[number - 1], fraction)
            preview.save(REVIEW / f"slide-{number:02d}-time-{int(fraction * 100):02d}.png")
            sequence.append((f"Slide {number}: {fraction:.0%} of playback", preview))
        montage(sequence, REVIEW / f"slide-{number:02d}-animation-storyboard.png")
    result = {"pptx_sha256": digest(path), "package": package,
              "slides": pages, "animations": gifs,
              "preview_method": "Composited media and positions read from the actual PPTX package",
              "google_slides_playback_verified": False}
    write_json(REVIEW / "package-review.json", result)
    return result


def check_archives_and_compile() -> dict:
    archive_path = ROOT / "01-uiuc-theme-overleaf.zip"
    manifest = json.loads((HERE / "overleaf-manifest.json").read_text())
    assert digest(archive_path) == manifest["sha256"]
    with tempfile.TemporaryDirectory(prefix="recycle-overleaf-check-") as folder:
        destination = Path(folder)
        with zipfile.ZipFile(archive_path) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == set(manifest["files"])
            for name, sha in manifest["files"].items():
                assert not Path(name).is_absolute() and ".." not in Path(name).parts
                assert hashlib.sha256(archive.read(name)).hexdigest() == sha
            archive.extractall(destination)
        completed = subprocess.run(
            ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "01-uiuc-theme.tex"],
            cwd=destination, capture_output=True, text=True, timeout=60,
        )
        (REVIEW / "overleaf-compilation-output.txt").write_text(completed.stdout + completed.stderr)
        assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-1000:]
        log = (destination / "01-uiuc-theme.log").read_text()
        issues = [line for line in log.splitlines() if re.search(r"Overfull|Underfull|Warning|^!", line)]
        assert not issues, issues
        compiled = destination / "01-uiuc-theme.pdf"
        with fitz.open(compiled) as rebuilt, fitz.open(ROOT / "01-uiuc-theme.pdf") as original:
            assert len(rebuilt) == len(original) == 16
            for page, expected in zip(rebuilt, original):
                assert page.rect == expected.rect
                assert page.get_text() == expected.get_text()
                assert page.get_pixmap().samples == expected.get_pixmap().samples
        result = {"overleaf_zip_sha256": digest(archive_path), "files": len(manifest["files"]),
                  "isolated_compile": True, "pages": 16, "latex_issues": issues,
                  "text_and_rendered_pages_match_local_pdf": True}
        if (destination / "01-uiuc-theme-animated.tex").is_file():
            animated_build = subprocess.run(
                ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "01-uiuc-theme-animated.tex"],
                cwd=destination, capture_output=True, text=True, timeout=60,
            )
            (REVIEW / "overleaf-animated-compilation-output.txt").write_text(
                animated_build.stdout + animated_build.stderr)
            assert animated_build.returncode == 0, animated_build.stdout[-3000:]
            with fitz.open(destination / "01-uiuc-theme-animated.pdf") as rebuilt:
                assert len(rebuilt) == 16
                result["animated_isolated_compile"] = True
                result["animated_javascript_objects"] = sum(
                    "/JavaScript" in rebuilt.xref_object(i) for i in range(1, rebuilt.xref_length()))
                assert result["animated_javascript_objects"] >= 4
    with zipfile.ZipFile(ROOT / "01-uiuc-theme-animations.zip") as archive:
        assert archive.testzip() is None
        assert {name for name in archive.namelist() if name.endswith(".gif")} == {
            f"{name}.gif" for name in ANIMATIONS}
        for name in ANIMATIONS:
            assert archive.read(f"{name}.gif") == (ASSETS / f"{name}.gif").read_bytes()
    result["animation_zip_matches_embedded_gifs"] = True
    write_json(REVIEW / "overleaf-review.json", result)
    return result


if __name__ == "__main__":
    REVIEW.mkdir(parents=True, exist_ok=True)
    presentation_result = review_presentation()
    overleaf_result = check_archives_and_compile()
    print(f"Checked 16 slides, {len(ANIMATIONS)} animated GIFs, all embedded relationships, notes and bounds.")
    print("Every cropped GIF pixel and playback interval matches its source.")
    print(f"Overleaf ZIP: {overleaf_result['files']} files; isolated 16-page compile, clean log, matching pages.")
