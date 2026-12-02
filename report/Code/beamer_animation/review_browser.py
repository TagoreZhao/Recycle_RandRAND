#!/usr/bin/env python3
"""Verify actual Chrome playback offline and the native animated PDF structure."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path

import fitz
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

from build import ANIMATIONS, HERE, OUT, ROOT, digest, write_json

REVIEW = ROOT / "review" / "beamer_animation"


def review_native_pdf():
    path = ROOT / "01-uiuc-theme-animated.pdf"
    issues = [line for line in (ROOT / "build" / "01-uiuc-theme-animated.log").read_text().splitlines()
              if re.search(r"Warning|Overfull|Underfull|^!", line)]
    assert not issues, issues
    with fitz.open(path) as animated, fitz.open(ROOT / "01-uiuc-theme.pdf") as still:
        assert len(animated) == len(still) == 16
        for page, expected in zip(animated, still):
            assert page.rect == expected.rect
            assert page.get_text() == expected.get_text()
        objects = [animated.xref_object(xref) for xref in range(1, animated.xref_length())]
        scripts = [obj for obj in objects if "/JavaScript" in obj]
        assert len(scripts) >= len(ANIMATIONS)
        script_refs = {int(ref) for obj in scripts for ref in re.findall(r"/JS (\d+) 0 R", obj)}
        labels = "\n".join(animated.xref_stream(ref).decode("latin1") for ref in script_refs)
        for name in ANIMATIONS:
            assert name in labels, name
        pages_with_frame_widgets = []
        for number, page in enumerate(animated, 1):
            _, refs = animated.xref_get_key(page.xref, "Annots")
            count = len(re.findall(r"\d+ 0 R", refs))
            if count > 2:
                pages_with_frame_widgets.append(number)
        assert pages_with_frame_widgets == sorted({settings["slide"] for settings in ANIMATIONS.values()}), pages_with_frame_widgets
    return {"file": path.name, "sha256": digest(path), "pages": 16,
            "vector_text_matches_static_pdf": True, "javascript_objects": len(scripts),
            "animated_slides": pages_with_frame_widgets, "latex_issues": issues,
            "adobe_reader_playback_verified": False}


def review_chrome():
    path = ROOT / "01-uiuc-theme-browser.html"
    requests, errors = [], []
    browser_binaries = sorted(Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux64/chrome"))
    assert browser_binaries, "Install Playwright Chromium before running this review"
    with sync_playwright() as playwright:
        # The older installed binary supports this environment's screenshot API.
        browser = playwright.chromium.launch(headless=True, executable_path=str(browser_binaries[0]),
                                             args=["--disable-gpu"])
        context = browser.new_context(viewport={"width": 1920, "height": 1140}, offline=True)
        page = context.new_page()
        page.on("request", lambda request: requests.append(request.url))
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(path.as_uri(), wait_until="load")
        def capture(locator, destination):
            bounds = locator.bounding_box()
            assert bounds and all(math.isfinite(value) for value in bounds.values()), bounds
            assert bounds["width"] > 10 and bounds["height"] > 10, bounds
            assert bounds["x"] >= 0 and bounds["y"] >= 0, bounds
            return page.screenshot(path=str(destination), clip=bounds)
        assert page.locator(".slide").count() == 16
        assert page.locator(".slide:not([hidden])").get_attribute("id") == "slide-1"
        assert page.locator("svg").count() == 16
        assert page.locator(".animation").count() == len(ANIMATIONS)
        # IDs in each inline vector slide must be globally unique.
        ids = page.locator("[id]").evaluate_all("nodes=>nodes.map(n=>n.id)")
        assert len(ids) == len(set(ids))
        for number in range(1, 17):
            page.select_option("#slide-choice", str(number))
            page.wait_for_function("n=>document.querySelector('#slide-'+n).hidden===false", arg=number)
            assert page.locator(".slide:not([hidden])").count() == 1
            capture(page.locator(f"#slide-{number}"), REVIEW / f"chrome-slide-{number:02d}.png")
        page.select_option("#slide-choice", "2")
        page.click("#present")
        page.wait_for_function("document.fullscreenElement!==null")
        assert page.evaluate("document.fullscreenElement.id") == "stage"
        page.screenshot(path=str(REVIEW / "chrome-fullscreen-slide-02.png"))
        page.keyboard.press("ArrowRight")
        assert page.locator(".slide:not([hidden])").get_attribute("id") == "slide-3"
        page.keyboard.press("ArrowLeft")
        assert page.locator(".slide:not([hidden])").get_attribute("id") == "slide-2"
        page.evaluate("document.exitFullscreen()")
        page.wait_for_function("document.fullscreenElement===null")
        motions = {}
        for name, settings in ANIMATIONS.items():
            page.select_option("#slide-choice", str(settings["slide"]))
            image = page.locator(f'#slide-{settings["slide"]} img[data-animation="{name}"]')
            image.wait_for(state="visible")
            page.wait_for_function("name=>{const i=document.querySelector('[data-animation=\"'+name+'\"]');return i.complete&&i.naturalWidth>0}", arg=name)
            first = capture(image, REVIEW / f"{name}-chrome-start.png")
            changed, elapsed = False, 0
            for attempt in range(1, 7):
                page.wait_for_timeout(400)
                elapsed += 400
                later = capture(image, REVIEW / f"{name}-chrome-later.png")
                difference = ImageChops.difference(Image.open(io.BytesIO(first)).convert("RGB"),
                                                  Image.open(io.BytesIO(later)).convert("RGB"))
                if difference.getbbox() is not None:
                    changed = True
                    break
            assert changed, f"No actual browser motion detected for {name}"
            motions[name] = {"actual_chrome_frame_changed": True, "wait_ms": elapsed,
                             "start_sha256": hashlib.sha256(first).hexdigest(),
                             "later_sha256": hashlib.sha256(later).hexdigest()}
            capture(page.locator(f'#slide-{settings["slide"]}'),
                    REVIEW / f"chrome-slide-{settings['slide']:02d}-later.png")
        external = [url for url in requests if not url.startswith(("file:", "data:"))]
        assert not external and not errors, (external, errors)
        version = browser.version
        browser.close()
    return {"file": path.name, "sha256": digest(path), "chrome_version": version,
            "offline_file_open_verified": True, "slides_checked": 16,
            "fullscreen_and_arrow_keys_verified": True, "svg_ids_unique": True,
            "external_requests": external, "javascript_errors": errors, "animations": motions}


if __name__ == "__main__":
    REVIEW.mkdir(parents=True, exist_ok=True)
    if "--diagnose" in sys.argv:
        with sync_playwright() as playwright:
            for binary in sorted(Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux64/chrome"), reverse=True):
                browser = playwright.chromium.launch(headless=True, executable_path=str(binary), args=["--disable-gpu"])
                page = browser.new_page(viewport={"width": 1280, "height": 778})
                page.set_content('<html><body style="background:#ddd"><h1>Screenshot check</h1></body></html>')
                try:
                    page.screenshot(path=str(REVIEW / (binary.parents[1].name + '-diagnostic.png')), timeout=5000)
                    print(binary, "screenshot OK", flush=True)
                except Exception as error:
                    print(binary, str(error).splitlines()[0], flush=True)
                browser.close()
        sys.exit(0)
    native = review_native_pdf()
    chrome = review_chrome()
    write_json(REVIEW / "playback-review.json", {"native_pdf": native, "chrome_browser_deck": chrome})
    print("Native PDF: 16 vector-text pages, embedded animation scripts, clean LaTeX compilation.")
    print(f"Chrome: all 16 slides, offline playback, full screen, navigation, and {len(ANIMATIONS)} moving GIFs verified.")
