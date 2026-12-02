#!/usr/bin/env python3
"""Render all PDF pages and decode GIFs for visual/layout review."""
from pathlib import Path
import hashlib, json, re
import fitz
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent.parent
REVIEW=ROOT/'review';REVIEW.mkdir(exist_ok=True)
pdf=ROOT/'01-uiuc-theme.pdf';doc=fitz.open(pdf)
assert len(doc)==16
page_audit=[];thumbs=[]
for i,page in enumerate(doc):
    pix=page.get_pixmap(dpi=180)
    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    im.save(REVIEW/f'slide-{i+1:02d}.png')
    im.thumbnail((900,506));thumb=Image.new('RGB',(910,536),'#ddd')
    thumb.paste(im,(5,25));ImageDraw.Draw(thumb).text((5,5),f'Slide {i+1}',fill='black');thumbs.append(thumb)
    spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
    outside=[s['text'] for s in spans if not fitz.Rect(s['bbox']).is_empty and
             not page.rect.contains(fitz.Rect(s['bbox']))]
    assert not outside,(i+1,outside)
    page_audit.append({'page':i+1,'dimensions_pt':list(page.rect)[2:],
                       'text_spans':len(spans),'outside_page':outside})
for name,start,stop in [('main-slides',0,8),('backup-slides',8,len(doc))]:
    sheet=Image.new('RGB',(1820,536*((stop-start+1)//2)),'white')
    for j,im in enumerate(thumbs[start:stop]):sheet.paste(im,((j%2)*910,(j//2)*536))
    sheet.save(REVIEW/(name+'.png'))

animations={}
active_figures=set(re.findall(r'\\plot\{([^/]+)/', (ROOT/'01-uiuc-theme.tex').read_text()))
for gif in sorted((ROOT/'assets').glob('*/animation.gif')):
    if gif.parent.name not in active_figures:
        continue
    meta=json.loads((gif.parent/'animation.json').read_text());frames=sorted((gif.parent/'frames').glob('frame_*.png'))
    assert len(frames)==len(meta['forward_times'])
    with Image.open(gif) as im:
        n=im.n_frames;durations=[];dimensions=[]
        for j in range(n):
            im.seek(j);im.load();durations.append(im.info.get('duration',0));dimensions.append(im.size)
        assert n==len(meta['order']) and len(set(dimensions))==1
    cols=5;w,h=330,240;sheet=Image.new('RGB',(w*cols,h*((len(frames)+cols-1)//cols)),'#ddd')
    for j,p in enumerate(frames):
        tile=Image.open(p).convert('RGB');tile.thumbnail((w,h-16));sheet.paste(tile,((j%cols)*w,(j//cols)*h+16))
        ImageDraw.Draw(sheet).text(((j%cols)*w+4,(j//cols)*h+2),p.stem,fill='black')
    sheet.save(REVIEW/(gif.parent.name+'-all-frames.png'))
    animations[gif.parent.name]={'decoded_frames':n,'forward_frames':len(frames),
        'dimensions':dimensions[0],'duration_seconds':sum(durations)/1000,'loop':0,
        'sha256':hashlib.sha256(gif.read_bytes()).hexdigest()}

log=(ROOT/'build/01-uiuc-theme.log').read_text()
issues=[line for line in log.splitlines() if re.search(r'Overfull|Underfull|Warning|^!',line)]
assert not issues,issues
audit={'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),'main_slides':8,
       'total_pages':len(doc),'pages':page_audit,'latex_issues':issues,'animations':animations,
       'visual_review':'Rendered pages and every distinct forward animation frame; reverse playback repeats those frames.'}
(REVIEW/'layout-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('Rendered',len(doc),'pages; decoded',len(animations),'GIFs; clean LaTeX log and page bounds.')
