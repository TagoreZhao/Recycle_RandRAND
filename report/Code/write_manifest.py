#!/usr/bin/env python3
"""Record final figure provenance and create the local animation preview."""
from pathlib import Path
import hashlib, html, json

ROOT=Path(__file__).resolve().parent.parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

figures={}
for inputs in sorted((ROOT/'Code').glob('*/inputs.json')):
    folder=inputs.parent;task=folder.name;out=ROOT/'assets'/task
    figures[task]={'inputs':json.loads(inputs.read_text()),
        'rendering':json.loads((folder/'audit.json').read_text()),
        'code_sha256':{p.name:digest(p) for p in folder.glob('*.py')},
        'derived_data':{str(p.relative_to(folder)):digest(p) for p in (folder/'data').glob('rendered_*.npz')},
        'generation_data':{str(p.relative_to(folder)):digest(p) for p in (folder/'data').glob('*')
                           if p.is_file() and p.name in ['generation.json','solution.npz','spectra.npz','operator.npz']},
        'outputs':{str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file()}}
manifest={'pdf_sha256':digest(ROOT/'01-uiuc-theme.pdf'),'source_sha256':digest(ROOT/'01-uiuc-theme.tex'),
    'main_slides':8,'reference_and_backup_slides':8,'original_benchmark_reruns':0,
    'new_solution_trajectories':1,'new_spectral_diagnostics':1,'figures':figures,
    'citation_metadata':'references.bib',
    'design_sources':['https://www.writing.engr.psu.edu/guidelines_AE_slides.pdf',
                      'https://mitcommlab.mit.edu/meche/commkit/technical-presentation/',
                      'https://mitcommlab.mit.edu/aeroastro/commkit/slide-design/'],
    'review_files':['review/layout-audit.json','review/numerical-audit.json','review/visual-review.md']}
(ROOT/'review/figure-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

cards=[]
names={'pde_solution':('PDE solution','Stochastic heat solution on the saved sphere mesh. New seeded solution-only trajectory; fixed symmetric log color scale.'),
       'latitude_banding':('Latitude banding','Drifting diffusivity on the saved production mesh. Fixed color scale.'),
       'gp_animation':('GP training','Observation covariance for 120 fixed training points along the saved ARD trajectory.'),
       'portfolio_animation':('Portfolio optimizer','512 physical stock weights. Signed transient iterates are retained; the zero-centered scale is fixed.')}
for task,(title,description) in names.items():
    meta=json.loads((ROOT/'assets'/task/'animation.json').read_text());n=len(meta['forward_times'])
    cards.append(f'''<section class="card" data-task="{task}">
<h2>{title}</h2><img src="assets/{task}/animation.gif" alt="{html.escape(description)}">
<p>{description}</p><div class="controls"><button type="button" class="toggle">Show still</button>
<label>Frame <input class="scrub" type="range" min="0" max="{n-1}" value="0"></label>
<a href="assets/{task}/animation.gif" download>Download GIF</a></div>
</section>''')
page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>STAT 527 animation preview</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f4f4;color:#1d2639;font:16px system-ui,sans-serif}
header,main{max-width:1250px;margin:auto;padding:25px}h1{margin:0 0 10px}header{border-bottom:4px solid #d75536}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:20px}
.card{background:white;padding:18px;border-radius:8px}h2{margin:0 0 15px;font-size:22px}.card img{width:100%;height:auto}
.card p{line-height:1.5;min-height:75px}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
button{padding:8px 12px;border:1px solid #1d2639;border-radius:4px;background:white;color:#1d2639;cursor:pointer}
a{color:#0072b2}input{width:100px;vertical-align:middle}</style>
<header><h1>STAT 527 animation preview</h1><p>Playback runs forward and backward through the saved sequence. The time or state label follows the displayed data.</p>
<a href="01-uiuc-theme.pdf">Open presentation PDF</a> · <a href="README.md">Reproduction guide</a></header><main>
'''+''.join(cards)+'''</main><script>
for(const card of document.querySelectorAll('.card')){
 const img=card.querySelector('img'),button=card.querySelector('.toggle'),slider=card.querySelector('.scrub');
 const base=`assets/${card.dataset.task}/`;let playing=true;
 button.addEventListener('click',()=>{playing=!playing;img.src=base+(playing?'animation.gif':'poster.png');button.textContent=playing?'Show still':'Play animation'});
 slider.addEventListener('input',()=>{playing=false;img.src=base+`frames/frame_${String(slider.value).padStart(3,'0')}.png`;button.textContent='Play animation'});
}
</script></html>'''
(ROOT/'animation-preview.html').write_text(page)
print('Wrote manifest for',len(figures),'figures and the local GIF preview.')
