#!/usr/bin/env python3
"""One-time cache collection. Rendering subsequently needs only this report."""
from pathlib import Path
import hashlib, json, shutil

HERE = Path(__file__).resolve().parent
SPDE = Path('/home/tagore_unix/repos/Preconditioner_Recycle/report')
GP = HERE.parents[1] / 'GP_train/ccpp'
RR = Path('/home/tagore_unix/repos/RandRAND/experiments')
PORT = RR / 'portfolio_optimization/huge_stock_market'
PORT_CACHE = PORT / 'output/osqp_daily_assets512_factors64_l32_v1'
TASKS = ['latitude_banding','sphere_mesh','pde_solution','pde_spectrum','gp_animation','portfolio_animation',
         'spectrum_illustration','contrast','mesh_refinement','case_iterations',
         'gp_iterations','spde_table','long_time','subspace_quality','gp_spectrum']
records = {}

def copy(task, src, name=None):
    dst = HERE / task / (name or ('data/' + src.name))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    records.setdefault(task, []).append({'source': str(src), 'copy': str(dst.relative_to(HERE/task)),
        'sha256': hashlib.sha256(dst.read_bytes()).hexdigest(), 'bytes': dst.stat().st_size})

for task in TASKS:
    (HERE/task/'data').mkdir(parents=True, exist_ok=True)
    (HERE/task/'original').mkdir(exist_ok=True)
    (HERE.parent/'assets'/task).mkdir(parents=True, exist_ok=True)
    copy(task, RR/'plotting/report/generate_figures.py', 'original/randrand_style_reference.py')
    shutil.copy2(HERE/'plotting.py', HERE/task/'plotting.py')
    (HERE/task/'render.py').write_text(
        'from pathlib import Path\nfrom plotting import render\n'
        f'render({task!r}, Path(__file__).resolve().parent)\n')

for task in ['latitude_banding','sphere_mesh','pde_solution','pde_spectrum']:
    for name in ['benchmark_final/run_config.mat','benchmark_final/run_config.json']:
        copy(task, SPDE/'ball_surface'/name)
    for name in ['define_kappa_list.m','solve_deflate_M_P_surface.m','build_sphere_mesh.m',
                 'assemble_fem_struct_surface.m','make_mesh_paper.m']:
        copy(task,SPDE/'ball_surface'/name,'original/'+name)
    if task in ['pde_solution','pde_spectrum']:
        copy(task,SPDE/'ball_surface/eval_cosine_modes_3d.m','original/eval_cosine_modes_3d.m')
    if task=='pde_spectrum':
        for name in ['eigsA_k500.mat','eigsA_large_k500.mat']:
            copy(task,SPDE/'ball_surface/ablation_subspace_capture/cache'/name)
        copy(task,RR/'plotting/report/figures/convergence_and_small_spectrum_robustness.png',
             'original/spectrum_style_reference.png')

copy('contrast',SPDE/'ball_surface/make_latitude_banding_contrast.m',
     'original/make_latitude_banding_contrast.m')

for task, ablation in [('contrast','ablation_contrast'),('mesh_refinement','ablation_mesh_refine'),
                       ('long_time','ablation_duration')]:
    root = SPDE/'ball_surface'/ablation
    copy(task,root/'ablation_all_stats.mat')
    copy(task,root/'make_ablation_paper.m','original/make_ablation_paper.m')
    for f in root.glob('*/*solver_iterations.csv'):
        copy(task,f,'data/'+f.parent.name+'/'+f.name)

for task in ['case_iterations','spde_table']:
    for geom in (['ball_surface'] if task=='case_iterations' else ['ball_surface','koch_snowflake','naca0012']):
        root = SPDE/geom/'benchmark_final'
        for name in ['run_config.json','paper_summary_table.csv']:
            copy(task,root/name,'data/'+geom+'/'+name)
        copy(task,SPDE/geom/'make_paper_summary_table.m','original/'+geom+'_summary.m')
        copy(task,SPDE/geom/'run_benchmark.m','original/'+geom+'_benchmark.m')
        if task=='case_iterations':
            copy(task,root/'make_iteration_vs_timestep_paper.m','original/make_iteration_vs_timestep_paper.m')
            for f in (root/'latitude_banding').glob('*solver_iterations.csv'):
                copy(task,f)

for task in ['gp_animation','gp_iterations','gp_spectrum']:
    for f in GP.glob('*.m'):
        copy(task,f,'original/'+f.name)
    files = ['run_config.json','training_results.csv','summary.csv']
    if task=='gp_iterations': files += ['solve_results.csv']
    if task=='gp_spectrum': files += ['spectrum_values.csv','spectrum_summary.csv','spectrum_full.mat']
    for name in files: copy(task,GP/'benchmark_ard_training'/name)
    if task=='gp_animation': copy(task,GP/'data/ccpp.csv')

copy('portfolio_animation',PORT_CACHE/'trajectory/checkpoint.mat')
copy('portfolio_animation',PORT_CACHE/'model.mat')
for f in (PORT_CACHE/'systems').glob('system_*.mat'):
    copy('portfolio_animation',f,'data/systems/'+f.name)
for name in ['trajectory/history.csv','report/portfolio_weights.csv','provenance.json','settings.json']:
    copy('portfolio_animation',PORT_CACHE/name)
for f in PORT.glob('*.m'):
    copy('portfolio_animation',f,'original/'+f.name)

for name in ['results.csv','results.mat']:
    copy('subspace_quality',SPDE/'ball_surface/ablation_subspace_capture'/name)
for f in (SPDE/'ball_surface/ablation_subspace_capture').glob('*.m'):
    copy('subspace_quality',f,'original/'+f.name)
for name in ['test_subspace_capture.m','subspace_capture.m','chebyshev_apply.m']:
    src=SPDE.parents[0]/'minsubspace_iteration'/name
    if src.exists():copy('subspace_quality',src,'original/'+name)

for task in TASKS:
    (HERE/task/'inputs.json').write_text(json.dumps(records[task],indent=2)+'\n')
    if task in ['pde_solution','pde_spectrum'] and (HERE/task/'README.md').exists():
        continue
    (HERE/task/'README.md').write_text(f'''# {task}

Run `python render.py` from this folder (or pass its absolute path).
Install the versions in `../requirements.txt` in your own Python environment.
The renderer reads only `data/`, checks all copied input hashes, and writes
`../../assets/{task}/`. It never runs the original experiments.

`inputs.json` records original paths, sizes, and SHA-256 hashes. `original/`
contains the source plotting/experiment routines for reference; `plotting.py`
is the complete adapted renderer and its shared style, copied here so this
folder can be regenerated independently. `audit.json` records transformations
and numerical endpoints. Original caches were copied, never modified.
''')
print('Collected',len(TASKS),'reproducibility folders;',sum(len(v) for v in records.values()),'copied inputs.')
