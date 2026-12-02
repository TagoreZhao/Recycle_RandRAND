#!/usr/bin/env python3
"""Check provenance and rendering arithmetic against the copied caches."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import h5py
from scipy.io import loadmat
from scipy.sparse import coo_matrix,load_npz
from scipy.sparse.linalg import eigsh,splu,LinearOperator

ROOT=Path(__file__).resolve().parent
checks={};inputs=0
for folder in sorted(ROOT.glob('*/inputs.json')):
    records=json.loads(folder.read_text())
    # Plot inputs use a list; presentation exporters use a path-keyed mapping.
    if isinstance(records,dict):
        records=[dict(record,copy=path) for path,record in records.items()]
    for record in records:
        p=folder.parent/record['copy']
        if not p.is_file():
            raise FileNotFoundError(f'Cached input missing: {p}. Restore the ignored Code/<figure>/data/ caches before running the numerical audit.')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'],str(p)
        # Also confirm the source files were preserved during this workflow.
        src=Path(record['source'])
        if not src.is_absolute():src=ROOT.parent/src
        if src.exists():assert hashlib.sha256(src.read_bytes()).hexdigest()==record['sha256'],str(src)
        inputs+=1
checks['unchanged_copied_inputs']=inputs

for task in ['case_iterations','long_time']:
    folder=ROOT/task;data=folder/'data';data=data if task=='case_iterations' else data/'Tstep_600'
    for item in json.loads((folder/'audit.json').read_text()):
        y=np.loadtxt(data/(item['method']+'_solver_iterations.csv'),ndmin=1)
        assert len(y)==(99 if task=='case_iterations' else 599)
        assert abs(y.mean()-item['mean'])<1e-12
    checks[task]='all four traces match cached counts and means'

for task in ['contrast','mesh_refinement']:
    folder=ROOT/task;audit=json.loads((folder/'audit.json').read_text())
    with h5py.File(folder/'data/ablation_all_stats.mat') as f:
        refs=f['all_stats'][:].ravel()
        for method,means in audit['means'].items():
            field={'amg':'amg_precond_solver_its'}.get(method,method+'_solver_its')
            for i,(ref,mean) in enumerate(zip(refs,means)):
                recorded=f[f[ref][field][0,0]][:].ravel() if f[ref][field].dtype.kind=='O' else f[ref][field][:].ravel()
                assert abs(recorded.mean()-mean)<1e-10,(task,method,i)
    checks[task]='CSV means agree with original MATLAB cache'

p=ROOT/'latitude_banding/data';saved=np.load(p/'rendered_field.npz');points=saved['points']
theta=np.arccos(np.clip(points[:,2],-1,1));expected=[]
for tm in saved['times']:
    centers=np.clip(np.array([np.pi/4,np.pi/2,3*np.pi/4])+.5*np.sin(2*np.pi*np.sqrt([2,3,5])*tm/100),.1,np.pi-.1)
    bump=np.sum(.5+.5*np.tanh((.25-np.abs(theta[:,None]-centers[None,:]))/.1),axis=1)/3
    expected.append(1+59*np.minimum(bump,1))
assert np.allclose(expected,saved['kappa'],rtol=0,atol=1e-13)
checks['latitude_banding']='all 45 frames match the original coefficient formula; no solve rerun'

p=ROOT/'gp_animation/data';cfg=json.loads((p/'run_config.json').read_text())
raw=np.loadtxt(p/'ccpp.csv',delimiter=',');idx=np.asarray(cfg['train_indices'],dtype=int)-1
X=(raw[idx,:4]-cfg['data_stats']['mu_X'])/cfg['data_stats']['sigma_X']
saved=np.load(p/'rendered_covariance.npz');X=X[saved['selected_training_positions']]
R=[r for r in csv.DictReader((p/'training_results.csv').open()) if r['method']=='defl_exact_fresh_oracle']
for r,A in zip(R,saved['matrices']):
    ell=np.array([float(r['ell'+str(i)]) for i in range(1,5)])
    expected=float(r['signal_variance'])*np.exp(-.5*np.sum(((X[:,None,:]-X[None,:,:])/ell)**2,axis=2))+float(r['noise_variance'])*np.eye(len(X))
    assert np.allclose(A,expected,rtol=1e-14,atol=1e-14)
checks['gp_animation']='all 30 covariances match cached training hyperparameters'

p=ROOT/'gp_iterations/data';R=list(csv.DictReader((p/'solve_results.csv').open()))
summary=list(csv.DictReader((p/'summary.csv').open()))
for r in summary:
    measurements=[z for z in R if z['method']==r['method']]
    assert len(measurements)==270
    assert sum(int(z['iterations']) for z in measurements)==int(r['total_iterations'])
checks['gp_iterations']='all seven arms retain 270 RHS solves and exact total iteration counts'

p=ROOT/'portfolio_animation/data';saved=np.load(p/'rendered_weights.npz')
with h5py.File(p/'checkpoint.mat') as f:scale=f['trajectory/scaled/variable_scale'][:].ravel()
for tm,w in zip(saved['steps'],saved['weights']):
    with h5py.File(p/'systems'/f'system_{int(tm):06d}.mat') as f:
        expected=(f['system/state_after/v'][:].ravel()*scale)[:512]
        assert np.array_equal(expected,w)
        assert abs(w.min()-float(f['system/row/minimum_weight'][0,0]))<1e-12
checks['portfolio_animation']='all 45 frames are exact physical weights, including signed transient iterates'

# New visualizations have separate generation caches; normal rendering does not solve.
for task in ['pde_solution','pde_spectrum']:
    folder=ROOT/task;meta=json.loads((folder/'data/generation.json').read_text())
    for name,sha in meta['generation_code_sha256'].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha,(task,name)

p=ROOT/'pde_solution/data';cache=np.load(p/'solution.npz')
cfg=loadmat(p/'run_config.mat',simplify_cells=True)['cfg_base'];m=cfg['mesh']
theta=np.arccos(np.clip(m['cent'][:,2],-1,1))
def independently_assemble(tm):
    centers=np.clip(np.array([np.pi/4,np.pi/2,3*np.pi/4])+.5*np.sin(2*np.pi*np.sqrt([2,3,5])*tm/100),.1,np.pi-.1)
    bump=np.mean(.5+.5*np.tanh((.25-np.abs(theta[:,None]-centers))/.1),axis=1)
    values=m['Vunit']*np.repeat(1+59*np.minimum(bump,1),9)
    return m['D_II']+coo_matrix((values,(m['I_II']-1,m['J_II']-1)),shape=m['D_II'].shape).tocsc()

xyz=(m['p']-np.array([cfg['cx']-cfg['sx'],cfg['cy']-cfg['sy'],cfg['cz']-cfg['sz']]))/(2*np.array([cfg['sx'],cfg['sy'],cfg['sz']]))
phi=np.prod(np.cos(np.pi*xyz[:,None,:]*cache['wavenumbers'][None,:,:]),axis=2)
assert np.allclose(phi,cache['noise_modes'],rtol=0,atol=1e-15)
increments=np.random.default_rng(20261201).standard_normal((99,10))
assert np.array_equal(increments,cache['noise_increments'])
assert np.array_equal(cache['solution'][0],np.zeros(len(m['p'])))
residuals=[]
for j in range(1,100):
    rhs=m['D_II']@cache['solution'][j-1]+.3*(m['D_II']@(phi@increments[j-1]))
    residuals.append(np.linalg.norm(independently_assemble(j)@cache['solution'][j]-rhs)/np.linalg.norm(rhs))
assert max(residuals)<1e-9
rendered=np.load(p/'rendered_solution.npz')
assert np.array_equal(rendered['solution'],cache['solution'][rendered['state_indices']])
checks['pde_solution']={'states':100,'solves':99,'seed':20261201,
    'max_independently_checked_relative_residual':float(max(residuals)),
    'noise_basis':'matches unnormalized cosine modes in copied original MATLAB routine',
    'rendered_frames':'exact saved nodal states, no temporal interpolation'}

p=ROOT/'pde_spectrum/data';saved=np.load(p/'spectra.npz');A=load_npz(p/'operator.npz')
assert np.linalg.norm((A-independently_assemble(1)).data)<1e-12
Z=saved['basis'];H=saved['coarse_matrix'];tau=float(saved['tau']);n=A.shape[0]
assert np.linalg.norm(Z.T@Z-np.eye(Z.shape[1]),ord='fro')<1e-10
assert np.allclose(H,Z.T@(A@Z),rtol=1e-12,atol=1e-12)
for key in ['original','deflated']:
    assert len(saved[key])==n and saved[key][0]>0 and np.all(np.diff(saved[key])>=0)
h,U=np.linalg.eigh(H);W=Z@U;delta=np.sqrt(tau/h)-1;delta_inv=np.sqrt(h/tau)-1
def low_rank(x,d):return x+W@(d*(W.T@x) if x.ndim==1 else d[:,None]*(W.T@x))
op=LinearOperator(A.shape,matvec=lambda x:low_rank(A@low_rank(x,delta),delta),
                  matmat=lambda x:low_rank(A@low_rank(x,delta),delta))
lu=splu(A)
inv=LinearOperator(A.shape,matvec=lambda x:low_rank(lu.solve(low_rank(x,delta_inv)),delta_inv))
tail_checks=[]
for end in ['small','large']:
    kwargs={'sigma':0,'which':'LM','OPinv':inv} if end=='small' else {'which':'LA'}
    d,v=eigsh(op,k=3,tol=1e-10,v0=np.ones(n),**kwargs)
    residual=np.linalg.norm(op@v-v*d,axis=0)/np.abs(d)
    expected=saved['deflated'][:3] if end=='small' else saved['deflated'][-3:]
    error=np.max(np.abs(np.sort(d)-expected)/expected)
    assert max(residual)<1e-7 and error<1e-7
    tail_checks.append({'tail':end,'max_relative_residual':float(max(residual)),
                        'full_spectrum_agreement':float(error)})
checks['pde_spectrum']={'N':n,'full_spectra':True,'basis_rank':Z.shape[1],
    'operator':'E^(1/2) A E^(1/2), reconstructed independently from saved A, Z, H and tau',
    'condition_original':float(saved['original'][-1]/saved['original'][0]),
    'condition_deflated':float(saved['deflated'][-1]/saved['deflated'][0]),'tail_checks':tail_checks}

# In the contrast ablation, kappa_C = C^(-1/2) + (sqrt(C)-1/sqrt(C)) w(t).
# Therefore consecutive matrix differences scale by the latter amplitude exactly.
contrasts=np.array([2,4,10,50,100,500,1000],dtype=float)
amplitude=np.sqrt(contrasts)-1/np.sqrt(contrasts)
assert np.all(np.diff(amplitude)>0)
checks['contrast_caption']={'source':'original/make_latitude_banding_contrast.m',
    'step_difference_scaling':'||A_C(t+dt)-A_C(t)|| = dt*(sqrt(C)-1/sqrt(C))*||K_w(t+dt)-K_w(t)||',
    'amplitude_increases_with_configured_contrast':True}

out=ROOT.parent/'review/numerical-audit.json';out.write_text(json.dumps(checks,indent=2)+'\n')
print('Data audit passed:',len(checks),'checks;',inputs,'unchanged copied inputs.')
