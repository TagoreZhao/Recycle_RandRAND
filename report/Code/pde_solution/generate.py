#!/usr/bin/env python3
"""Generate only a solution trajectory; ordinary rendering reuses this cache."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.sparse.linalg import splu
from sphere_model import read_model,noise_modes,system

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'

def main(force=False):
    path=DATA/'solution.npz'
    if path.exists() and not force:
        print('Reusing',path);return
    cfg,m=read_model(DATA)
    params=json.loads((DATA/'run_config.json').read_text())['params']
    dt=float(params['dt']);sigma=float(params['sigma']);steps=int(params['Tstep'])
    seed=20261201;rng=np.random.default_rng(seed)
    phi,kvec=noise_modes(cfg,m,int(params['Kmodes']))
    increments=np.sqrt(dt)*rng.standard_normal((steps-1,len(kvec)))
    u=np.zeros((steps,len(m['p'])));mass=m['D_II'];residuals=[]
    for j in range(1,steps):
        A=system(m,j*dt,dt)
        rhs=mass@u[j-1]+sigma*(mass@(phi@increments[j-1]))
        u[j]=splu(A).solve(rhs)
        residuals.append(float(np.linalg.norm(A@u[j]-rhs)/np.linalg.norm(rhs)))
    np.savez_compressed(path,times=np.arange(steps)*dt,solution=u,noise_increments=increments,
                        noise_modes=phi,wavenumbers=kvec,points=m['p'],triangles=m['t']-1,
                        relative_residuals=residuals)
    settings={'kind':'new solution-only visualization trajectory; not the original benchmark realization',
              'seed':seed,'rng':'NumPy default_rng (PCG64)','dt':dt,'sigma':sigma,
              'states':steps,'solves':steps-1,'noise_modes':len(kvec),'coefficient':'latitude_banding, contrast=60',
              'equation':'(M + dt K(t_j)) u_j = M u_(j-1) + sigma M Phi dBeta_j',
              'initial_condition':'zero','solver':'sparse direct LU','max_relative_residual':max(residuals),
              'generation_code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in [HERE/'generate.py',HERE/'sphere_model.py']}}
    (DATA/'generation.json').write_text(json.dumps(settings,indent=2)+'\n')
    print('Saved',steps,'solution states; maximum residual',max(residuals),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--force',action='store_true')
    main(parser.parse_args().force)
