#!/usr/bin/env python3
"""Compute actual randomized range deflation and full PDE spectra once."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from scipy.linalg import eigh,qr
from scipy.io import loadmat
from scipy.sparse import save_npz
from scipy.sparse.linalg import splu,eigsh,LinearOperator
from sphere_model import read_model,system

HERE=Path(__file__).resolve().parent;DATA=HERE/'data'

def main():
    if (DATA/'spectra.npz').exists():
        print('Reusing full computed spectra.');return
    start=time.monotonic();_,m=read_model(DATA);A=system(m,1);n=A.shape[0]
    save_npz(DATA/'operator.npz',A)
    cached=[]
    for name in ['eigsA_k500.mat','eigsA_large_k500.mat']:
        old=loadmat(DATA/name,simplify_cells=True)
        ids=[0,len(old['D'])//2,len(old['D'])-1];v=old['V'][:,ids];d=old['D'][ids]
        rel=np.linalg.norm(A@v-v*d,axis=0)/np.maximum(np.abs(d),np.finfo(float).tiny)
        cached.append({'file':name,'tested_indices':ids,'relative_eigenpair_residuals':rel.tolist(),
                       'compatible_with_this_operator':bool(np.max(rel)<1e-7)})
    print('Checked old eigenpair caches:',cached,flush=True)
    print('Computing full unpreconditioned spectrum, n =',n,flush=True)
    eigenvalues=eigh(A.toarray(order='F'),eigvals_only=True,driver='evr',overwrite_a=True,
                     check_finite=False)
    seed=20261202;rng=np.random.default_rng(seed);rank=500;rounds=4
    # Inverse action captures small modes; A action captures large modes.
    # Reorthogonalize every round. These are random range bases, not eigenvectors.
    omega_small=rng.standard_normal((n,rank));omega_large=rng.standard_normal((n,rank))
    factor=splu(A);small=omega_small.copy();large=omega_large.copy()
    for iteration in range(rounds):
        small=qr(factor.solve(small),mode='economic',check_finite=False)[0]
        large=qr(A@large,mode='economic',check_finite=False)[0]
        print('Randomized range round',iteration+1,flush=True)
    Z=qr(np.column_stack([small,large]),mode='economic',check_finite=False)[0]
    H=Z.T@(A@Z);h,U=eigh(H,check_finite=False);assert h[0]>0
    tau=float(np.median(eigenvalues));W=Z@U;delta=np.sqrt(tau/h)-1
    # F = E^(1/2), E = I - ZZ^T + tau Z (Z^T A Z)^(-1) Z^T.
    # Materialize F A F via two low-rank products; retain sparse A and Z.
    print('Materializing symmetric deflated operator.',flush=True)
    AW=A@W
    V=AW*delta+.5*((W*delta)@(W.T@AW))*delta
    transformed=A.toarray(order='F')+V@W.T+W@V.T
    transformed=(transformed+transformed.T)*.5
    print('Computing full deflated spectrum.',flush=True)
    deflated=eigh(transformed,eigvals_only=True,driver='evr',overwrite_a=True,check_finite=False)
    assert eigenvalues[0]>0 and deflated[0]>0
    del transformed,V
    def apply_sqrt(x,d):
        w=W.T@x
        return x+W@(d*w if x.ndim==1 else d[:,None]*w)
    def f(x):return apply_sqrt(x,delta)
    def fi(x):return apply_sqrt(x,np.sqrt(h/tau)-1)
    op=LinearOperator(A.shape,matvec=lambda x:f(A@f(x)),matmat=lambda x:f(A@f(x)))
    inv=LinearOperator(A.shape,matvec=lambda x:fi(factor.solve(fi(x))))
    # Independently verify both ends and eigenpair residuals against full LAPACK spectra.
    validation=[]
    for label,operator,inverse,full in [('original',A,LinearOperator(A.shape,matvec=factor.solve),eigenvalues),
                                       ('deflated',op,inv,deflated)]:
        for end in ['small','large']:
            kwargs={'sigma':0,'which':'LM','OPinv':inverse} if end=='small' else {'which':'LA'}
            d,v=eigsh(operator,k=4,tol=1e-10,v0=np.ones(n),**kwargs)
            rel=np.linalg.norm(operator@v-v*d,axis=0)/np.abs(d)
            expected=full[:4] if end=='small' else full[-4:]
            error=float(np.max(np.abs(np.sort(d)-expected)/expected))
            validation.append({'operator':label,'tail':end,'relative_residuals':rel.tolist(),
                               'relative_full_spectrum_agreement':error})
            assert max(rel)<1e-7 and error<1e-7
    np.savez_compressed(DATA/'spectra.npz',original=eigenvalues,deflated=deflated,tau=tau,
                        basis=Z,coarse_matrix=H,small_sketch=omega_small,large_sketch=omega_large,
                        small_basis=small,large_basis=large)
    settings={'N':n,'time':1,'dt':1,'coefficient':'latitude_banding, contrast=60, minimum=1',
              'seed':seed,'rng':'NumPy default_rng (PCG64)','small_rank':rank,'large_rank':rank,
              'range_rounds':rounds,'tau':tau,'tau_selection':'median unpreconditioned eigenvalue',
              'basis':'orth([orth(A^(-q) Omega_small), orth(A^q Omega_large)])',
              'deflation':'E = I - ZZ^T + tau Z (Z^T A Z)^(-1) Z^T',
              'symmetric_operator':'E^(1/2) A E^(1/2)','full_spectra':True,
              'condition_original':float(eigenvalues[-1]/eigenvalues[0]),
              'condition_deflated':float(deflated[-1]/deflated[0]),
              'basis_orthogonality_error':float(np.linalg.norm(Z.T@Z-np.eye(2*rank),ord='fro')),
              'cached_eigenpair_checks':cached,'validation':validation,
              'new_diagnostics':'single current-operator illustration targeting BOTH tails; no recycling benchmark rerun',
              'elapsed_seconds':time.monotonic()-start,
              'generation_code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in [HERE/'generate.py',HERE/'sphere_model.py']}}
    (DATA/'generation.json').write_text(json.dumps(settings,indent=2)+'\n')
    print('Saved full spectra:',settings['condition_original'],'->',settings['condition_deflated'],flush=True)

if __name__=='__main__':main()
