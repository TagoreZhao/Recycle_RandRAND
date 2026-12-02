"""Saved surface FEM discretization and the original latitude-band coefficient."""
import numpy as np
from scipy.io import loadmat
from scipy.sparse import coo_matrix

def read_model(data):
    cfg=loadmat(data/'run_config.mat',simplify_cells=True)['cfg_base']
    return cfg,cfg['mesh']

def coefficient(points,time,contrast=60,tmax=100):
    theta=np.arccos(np.clip(points[:,2],-1,1))
    centers=np.clip(np.array([np.pi/4,np.pi/2,3*np.pi/4])+
                    .5*np.sin(2*np.pi*np.sqrt([2,3,5])*time/tmax),.1,np.pi-.1)
    bump=(.5+.5*np.tanh((.25-np.abs(theta[:,None]-centers))/.1)).mean(axis=1)
    return 1+(contrast-1)*np.minimum(bump,1)

def system(mesh,time,dt=1):
    values=mesh['Vunit']*np.repeat(coefficient(mesh['cent'],time),9)
    stiff=coo_matrix((values,(mesh['I_II']-1,mesh['J_II']-1)),
                     shape=mesh['D_II'].shape).tocsc()
    return mesh['D_II']+dt*stiff

def noise_modes(cfg,mesh,count):
    maxk=int(np.ceil((2*count)**(1/3)))+2
    candidates=[(x*x+y*y+z*z,x,y,z) for x in range(maxk+1)
                for y in range(maxk+1) for z in range(maxk+1) if x+y+z]
    kvec=np.array([v[1:] for v in sorted(candidates,key=lambda v:(v[0],v[1],v[2]))[:count]])
    lengths=2*np.array([cfg['sx'],cfg['sy'],cfg['sz']])
    origin=np.array([cfg['cx']-cfg['sx'],cfg['cy']-cfg['sy'],cfg['cz']-cfg['sz']])
    xyz=(mesh['p']-origin)/lengths
    phi=np.prod(np.cos(np.pi*xyz[:,None,:]*kvec[None,:,:]),axis=2)
    factors=np.where(kvec==0,1/np.sqrt(lengths),np.sqrt(2/lengths))
    return phi*np.prod(factors,axis=1),kvec
