#!/usr/bin/env python3
"""Create native PDF animation frames and a portable vector browser deck.

Uses only the existing GIF caches, current Beamer PDF, PyMuPDF, and Pillow.
No solver, experiment, or plot rendering is rerun.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import re
import shutil
from pathlib import Path
from importlib.metadata import version

import fitz
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = HERE / "data"
OUT = ROOT / "assets" / "beamer_animation"
ANIMATIONS = {
    "pde_solution": {"slide": 2, "crop": (65, 55, 605, 535), "label": "PDE solution"},
    "gp_animation": {"slide": 2, "crop": (138, 45, 591, 490), "label": "GP covariance"},
    "portfolio_animation": {"slide": 2, "crop": (65, 65, 613, 489), "label": "Portfolio weights"},
    "latitude_banding": {"slide": 5, "crop": (65, 55, 605, 535), "label": "Latitude diffusivity"},
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def cache_inputs():
    records = {}
    sources = {ROOT / "01-uiuc-theme.pdf": DATA / "source.pdf"}
    for name in ANIMATIONS:
        for filename in ("animation.gif", "animation.json", "background_poster.png"):
            sources[ROOT / "assets" / name / filename] = DATA / name / filename
    for source, copy in sources.items():
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, copy)
        records[str(copy.relative_to(HERE))] = {"source": str(source.relative_to(ROOT)),
                                              "sha256": digest(copy)}
    write_json(HERE / "inputs.json", records)


def make_frames():
    OUT.mkdir(parents=True, exist_ok=True)
    config_lines = ["% Generated from cached GIFs by Code/beamer_animation/build.py"]
    animations = {}
    for name, settings in ANIMATIONS.items():
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        hashes = {}
        durations = []
        with Image.open(DATA / name / "animation.gif") as gif:
            frame_count = gif.n_frames
            for index in range(frame_count):
                gif.seek(index)
                frame = gif.convert("RGB").crop(settings["crop"])
                path = folder / f"frame_{index:03d}.png"
                frame.save(path)
                hashes[path.name] = digest(path)
                durations.append(gif.info["duration"])
        if len(set(durations)) != 1:
            raise ValueError("This PDF animation entrypoint requires uniform cached GIF timing")
        rate = 1000 / durations[0]
        metadata = json.loads((DATA / name / "animation.json").read_text())
        poster = metadata["poster_forward_frame"]
        config_lines.append(
            r"\expandafter\newcommand\csname animation@" + name + r"/background_poster.png\endcsname[2]{%" + "\n"
            + r"  \animategraphics[width=#1,height=#2,keepaspectratio,autoplay,loop,controls=none," + "\n"
            + f"    poster={poster},label={name}]{{{rate:g}}}"
            + "{assets/beamer_animation/" + name + "/frame_}{000}{" + f"{frame_count - 1:03d}" + "}%\n}"
        )
        animations[name] = {"slide": settings["slide"], "frames": frame_count,
                            "crop_px": list(settings["crop"]), "fps": rate,
                            "poster_frame": poster, "duration_ms": sum(durations),
                            "frame_sha256": hashes}
    (OUT / "config.tex").write_text("\n".join(config_lines) + "\n", encoding="utf-8")
    return animations


def locate_poster(document, name, slide):
    with Image.open(DATA / name / "background_poster.png") as source:
        source = source.convert("RGB")
        expected_size, expected_pixels = source.size, source.tobytes()
    matches = []
    for image in document[slide - 1].get_image_info(xrefs=True):
        if (image["width"], image["height"]) == expected_size:
            raw = document.extract_image(image["xref"])["image"]
            with Image.open(io.BytesIO(raw)) as decoded:
                if decoded.convert("RGB").tobytes() == expected_pixels:
                    matches.append((image["xref"], list(image["bbox"])))
    if len(matches) != 1:
        raise ValueError(f"Poster identification failed for {name}: {matches}")
    return matches[0]


def prefix_svg_ids(svg, prefix):
    ids = {item: prefix + item for item in re.findall(r'\bid="([^"]+)"', svg)}
    svg = re.sub(r'\bid="([^"]+)"', lambda match: 'id="' + ids[match[1]] + '"', svg)
    return re.sub(r'(?<=["(])#([^"\)]+)',
                  lambda match: "#" + ids.get(match[1], match[1]), svg)


def remove_soft_shadow_artifacts(svg):
    """Omit only Beamer's black shadow paths whose PDF soft masks export poorly."""
    count = 0
    for mask in re.findall(r'<mask id="([^"]+)" mask-type="luminance"', svg):
        pattern = r'<g mask="url\(#' + re.escape(mask) + r'\)">\s*<path\b[^>]+/>\s*</g>'
        svg, removed = re.subn(pattern, "", svg)
        count += removed
    return svg, count


def make_browser_deck(animations):
    document = fitz.open(DATA / "source.pdf")
    assert len(document) == 16
    for name, settings in ANIMATIONS.items():
        xref, bbox = locate_poster(document, name, settings["slide"])
        animations[name]["rectangle_pdf_pt"] = bbox
        white = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 1, 1), False)
        white.clear_with(255)
        document[settings["slide"] - 1].replace_image(xref, pixmap=white)
    svg_dir = OUT / "slides"
    svg_dir.mkdir(exist_ok=True)
    sections, choices = [], []
    omitted_shadows = 0
    for number, page in enumerate(document, 1):
        svg = prefix_svg_ids(page.get_svg_image(text_as_path=True), f"s{number}_")
        svg, removed = remove_soft_shadow_artifacts(svg)
        omitted_shadows += removed
        (svg_dir / f"slide-{number:02d}.svg").write_text(svg, encoding="utf-8")
        title = page.get_text().splitlines()[0]
        choices.append(f'<option value="{number}">{number}. {html.escape(title)}</option>')
        overlays = []
        for name, settings in ANIMATIONS.items():
            if settings["slide"] != number:
                continue
            x0, y0, x1, y1 = animations[name]["rectangle_pdf_pt"]
            encoded = base64.b64encode((ROOT / "assets" / "powerpoint" / f"{name}.gif").read_bytes()).decode("ascii")
            # These GIFs have already been checked against the source pixels/timing.
            style = f"left:{x0 / page.rect.width * 100:.8f}%;top:{y0 / page.rect.height * 100:.8f}%;"
            style += f"width:{(x1 - x0) / page.rect.width * 100:.8f}%;height:{(y1 - y0) / page.rect.height * 100:.8f}%;"
            overlays.append(f'<img class="animation" data-animation="{name}" '
                            f'alt="{html.escape(settings["label"])}" style="{style}" '
                            f'data-src="data:image/gif;base64,{encoded}">')
        sections.append(f'<section class="slide" id="slide-{number}" aria-label="{html.escape(title)}" hidden>'
                        + svg + "".join(overlays) + "</section>")
    document.close()
    page = r'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>STAT 527 — animated vector presentation</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#1d2639;color:white;font:15px system-ui,sans-serif}
.toolbar{display:flex;gap:12px;align-items:center;justify-content:center;height:58px;padding:8px}
button,select{font:inherit;background:white;color:#1d2639;border:0;border-radius:4px;padding:8px}
select{max-width:55vw}.stage{display:flex;align-items:center;justify-content:center;min-height:calc(100vh - 58px)}
.slide{position:relative;aspect-ratio:16/9;width:min(100vw,calc((100vh - 58px)*16/9));background:white}
.slide[hidden]{display:none}.slide>svg{display:block;position:absolute;inset:0;width:100%;height:100%}
.animation{position:absolute;display:block;object-fit:fill}.stage:fullscreen{height:100vh;background:black}
.stage:fullscreen .slide{width:min(100vw,calc(100vh*16/9))}
</style>
<nav class="toolbar" aria-label="Presentation controls"><button id="previous">Previous</button>
<select id="slide-choice" aria-label="Choose slide">CHOICES</select>
<button id="next">Next</button><button id="present">Present full screen</button>
<span id="counter"></span></nav><main class="stage" id="stage">SECTIONS</main>
<script>
const slides=[...document.querySelectorAll('.slide')],choice=document.querySelector('#slide-choice');
let current=0;
function show(number){
  const target=Math.max(1,Math.min(slides.length,number));
  for(let i=0;i<slides.length;i++){
    slides[i].hidden=i!==target-1;
    for(const img of slides[i].querySelectorAll('.animation')){
      if(i===target-1){if(!img.getAttribute('src'))img.src=img.dataset.src;}
      else img.removeAttribute('src');
    }
  }
  current=target;choice.value=String(current);document.querySelector('#counter').textContent=`${current} / ${slides.length}`;
  history.replaceState(null,'',`#${current}`);
}
document.querySelector('#previous').addEventListener('click',()=>show(current-1));
document.querySelector('#next').addEventListener('click',()=>show(current+1));
choice.addEventListener('change',()=>show(Number(choice.value)));
document.querySelector('#present').addEventListener('click',async()=>{
  if(!document.fullscreenElement)await document.querySelector('#stage').requestFullscreen();
  else await document.exitFullscreen();
});
document.addEventListener('keydown',event=>{
  if(event.target.tagName==='SELECT')return;
  if(['ArrowRight','ArrowDown','PageDown',' '].includes(event.key)){event.preventDefault();show(current+1);}
  if(['ArrowLeft','ArrowUp','PageUp'].includes(event.key)){event.preventDefault();show(current-1);}
  if(event.key==='Home'){event.preventDefault();show(1);}
  if(event.key==='End'){event.preventDefault();show(slides.length);}
});
show(Number(location.hash.slice(1))||1);
</script></html>'''.replace("CHOICES", "".join(choices)).replace("SECTIONS", "".join(sections))
    destination = ROOT / "01-uiuc-theme-browser.html"
    destination.write_text(page, encoding="utf-8")
    return {"file": destination.name, "sha256": digest(destination), "bytes": destination.stat().st_size,
            "slides": len(sections), "graphics": "Native PDF paths exported to inline SVG; GIFs are separate overlays",
            "omitted_soft_shadows": omitted_shadows,
            "external_resources": 0}


if __name__ == "__main__":
    cache_inputs()
    manifest = make_frames()
    browser = make_browser_deck(manifest)
    audit = {"animations": manifest, "browser": browser, "numerical_experiments_rerun": 0,
             "source_pdf_sha256": digest(DATA / "source.pdf"),
             "dependencies": {name: version(name) for name in ("PyMuPDF", "Pillow")},
             "code_sha256": {p.name: digest(p) for p in HERE.glob("*.py")}}
    write_json(HERE / "audit.json", audit)
    write_json(OUT / "manifest.json", audit)
    print(f"Prepared {sum(a['frames'] for a in manifest.values())} native PDF animation frames.")
    print(f"Created {browser['slides']} vector browser slides: {browser['bytes'] / 1024 / 1024:.2f} MiB.")
