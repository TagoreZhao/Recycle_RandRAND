"""Self-contained report renderer. Cached measurements only; no numerical solves."""
from __future__ import annotations
import csv, hashlib, json, os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/recycle-slides-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm, LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.io import loadmat
import h5py
from PIL import Image, ImageDraw

NAVY='#1D2639'; ORANGE='#D75536'; BLUE='#0072B2'; GREEN='#009E73'; GOLD='#A87900'
BASES=[('chol','Frozen Cholesky',NAVY,'--'),('ichol','iChol',GOLD,':'),
       ('amg','AMG',BLUE,'-.'),('two_level_sketch_tent_chebychev','Recycled deflation',ORANGE,'-')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelsize':16,
 'axes.titlesize':15,'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':12,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'axes.labelcolor':NAVY,
 'text.color':NAVY,'axes.edgecolor':NAVY,'pdf.fonttype':42,'savefig.facecolor':'white'})

def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def save(fig,out,name='plot'):
    for ax in fig.axes:
        for line in ax.lines:
            if line.get_transform()!=ax.transData:continue
            x=np.asarray(line.get_xdata(),dtype=float);y=np.asarray(line.get_ydata(),dtype=float)
            valid=np.isfinite(x)&np.isfinite(y)
            if valid.any():
                xmin,xmax=sorted(ax.get_xlim());ymin,ymax=sorted(ax.get_ylim())
                assert np.all((x[valid]>=xmin)&(x[valid]<=xmax)),(name,'clipped x data')
                assert np.all((y[valid]>=ymin)&(y[valid]<=ymax)),(name,'clipped y data')
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.07)
    fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)

def finish(ax,log=False):
    if log:ax.set_yscale('log')
    ax.tick_params(length=3,pad=4)
    ax.yaxis.set_major_locator(MaxNLocator(5,integer=True)) if not log else None

def trace(ax,data,step=1):
    audit=[]
    for key,label,color,style in BASES:
        y=np.loadtxt(data/(key+'_solver_iterations.csv'),ndmin=1)
        x=np.arange(1,len(y)+1)*step
        ax.plot(x,y,label=label,color=color,linestyle=style,lw=2.0)
        audit.append({'method':key,'n':len(y),'mean':float(y.mean()),'min':float(y.min()),
                      'max':float(y.max()),'first':float(y[0]),'last':float(y[-1])})
    ax.set_xlabel('Time step');ax.set_ylabel('PCG iterations');finish(ax,True)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.25),ncol=2,frameon=False,
              handlelength=2.5,columnspacing=1.0)
    return audit

def make_gif(images,out,times,poster=0,duration=100):
    # Reverse playback makes the end-to-start loop continuous without inventing data.
    order=list(range(len(images)))+list(range(len(images)-2,0,-1))
    images[poster].save(out/'poster.png')
    # A shared palette avoids frame-dependent color quantization and flicker.
    sample=Image.new('RGB',(images[0].width*3,images[0].height))
    for i,j in enumerate([0,len(images)//2,len(images)-1]):sample.paste(images[j],(i*images[j].width,0))
    palette=sample.quantize(colors=256)
    encoded=[images[i].quantize(palette=palette,dither=Image.Dither.NONE) for i in order]
    encoded[0].save(out/'animation.gif',save_all=True,append_images=encoded[1:],
                    duration=duration,loop=0,disposal=2,optimize=False)
    frame_dir=out/'frames';frame_dir.mkdir(exist_ok=True)
    for old in frame_dir.glob('frame_*.png'):old.unlink()
    for i,im in enumerate(images):im.save(frame_dir/f'frame_{i:03d}.png')
    (out/'animation.json').write_text(json.dumps({'forward_times':list(map(float,times)),
        'playback':'forward then reverse; time/step label follows the actual cached state',
        'order':order,'duration_ms':duration,'poster_forward_frame':poster},indent=2)+'\n')
    contact=Image.new('RGB',(images[0].width*3,images[0].height*2),'white')
    for i,j in enumerate(np.linspace(0,len(images)-1,6).astype(int)):
        contact.paste(images[j],((i%3)*images[0].width,(i//3)*images[0].height))
    contact.thumbnail((1800,1200));contact.save(out/'contact_sheet.png')

def fig_image(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())

def mesh_input(data):
    d=loadmat(data/'run_config.mat',simplify_cells=True)
    m=d['cfg_base']['mesh'];return np.asarray(m['p']),np.asarray(m['t'],dtype=int)-1

def sphere(ax,p,t,values=None,edges=False,norm=None,cmap='viridis'):
    col=Poly3DCollection(p[t],antialiaseds=False,edgecolors=(.12,.16,.22,.8) if edges else 'none',
                         linewidths=.24 if edges else 0)
    if values is None:col.set_facecolor('#BBD7E8')
    else:col.set_facecolor(plt.get_cmap(cmap)(norm(values[t].mean(axis=1))))
    ax.add_collection3d(col);ax.set(xlim=(-1.03,1.03),ylim=(-1.03,1.03),zlim=(-1.03,1.03))
    ax.set_proj_type('ortho');ax.set_box_aspect((1,1,1),zoom=1.55);ax.view_init(22,-45);ax.set_axis_off()
    return col

def sphere_mesh(data,out):
    from matplotlib.patches import ConnectionPatch
    from mpl_toolkits.mplot3d import proj3d
    p,t=mesh_input(data)
    fig=plt.figure(figsize=(5.1,4.0),dpi=180)
    ax=fig.add_axes([-.07,.07,.79,.91],projection='3d')
    sphere(ax,p,t,edges=True)
    # Tangent view of a small front-facing patch; original triangulation unchanged.
    angle=np.deg2rad(22)
    normal=np.array([np.cos(angle)/np.sqrt(2),-np.cos(angle)/np.sqrt(2),np.sin(angle)])
    horizontal=np.array([1/np.sqrt(2),1/np.sqrt(2),0])
    vertical=np.cross(normal,horizontal)
    xy=np.column_stack([p@horizontal,p@vertical])
    cent=p[t].mean(axis=1)
    local=(cent@normal>.97)&(np.max(np.abs(xy[t]),axis=(1,2))<=.11)
    patch=t[local]
    inset=fig.add_axes([.64,.13,.33,.44],facecolor='white')
    inset.triplot(xy[:,0],xy[:,1],patch,color=NAVY,lw=1.05)
    inset.set(xlim=(-.11,.11),ylim=(-.11,.11),aspect='equal')
    inset.set_xticks([]);inset.set_yticks([])
    for spine in inset.spines.values():spine.set_visible(True);spine.set_color(ORANGE);spine.set_linewidth(1.5)
    inset.set_title('Mesh detail',fontsize=13,pad=7)
    corners=np.array([[-.11,-.11],[.11,-.11],[.11,.11],[-.11,.11],[-.11,-.11]])
    border=normal+corners[:,0,None]*horizontal+corners[:,1,None]*vertical
    border=1.003*border/np.linalg.norm(border,axis=1)[:,None]
    ax.plot(*border.T,c=ORANGE,lw=2.2,zorder=100)
    fig.canvas.draw()
    x,y,_=proj3d.proj_transform(*border[1],ax.get_proj())
    fig.add_artist(ConnectionPatch(xyA=(x,y),coordsA=ax.transData,
                                  xyB=(0,.5),coordsB=inset.transAxes,
                                  arrowstyle='-',color=ORANGE,lw=1.5))
    save(fig,out)
    return {'N':len(p),'triangles':len(t),'h0':.05,'source':'cached production mesh',
            'inset':'orthographic tangent projection of original front-facing triangles',
            'inset_triangles':int(local.sum()),'inset_half_width':.11}

def pde_solution(data,out):
    saved=np.load(data/'solution.npz');p=saved['points'];t=saved['triangles']
    ids=np.unique(np.round(np.linspace(1,len(saved['times'])-1,45)).astype(int))
    times=saved['times'][ids];u=saved['solution'][ids]
    bound=float(np.max(np.abs(saved['solution'])))
    norm=SymLogNorm(linthresh=.01,linscale=.7,vmin=-bound,vmax=bound,base=10);images=[]
    fig=plt.figure(figsize=(5.1,3.4),dpi=160)
    ax=fig.add_axes([-.09,.01,.93,.89],projection='3d')
    col=sphere(ax,p,t,u[0],norm=norm,cmap='coolwarm')
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='coolwarm'),
                    cax=fig.add_axes([.75,.18,.035,.55]))
    cb.set_label('Solution $u$ (symlog)',fontsize=12)
    cb.set_ticks([-bound,-.02,0,.02,bound])
    cb.set_ticklabels([f'{v:.3g}' for v in [-bound,-.02,0,.02,bound]])
    cb.ax.tick_params(labelsize=11)
    title=fig.text(.43,.94,'',ha='center',fontsize=14,color=NAVY)
    for tm,v in zip(times,u):
        col.set_facecolor(plt.get_cmap('coolwarm')(norm(v[t].mean(axis=1))))
        title.set_text(f'Stochastic heat solution  |  t = {tm:04.0f}')
        images.append(fig_image(fig))
    plt.close(fig)
    # Choose a saved state with a visibly varying spatial solution.
    poster=int(np.argmax(np.std(u,axis=1)))
    make_gif(images,out,times,poster=poster)
    images[poster].crop((65,55,605,535)).save(out/'background_poster.png')
    np.savez_compressed(data/'rendered_solution.npz',state_indices=ids,times=times,solution=u,
                        points=p,triangles=t)
    return {'N':len(p),'forward_frames':len(ids),'state_indices':ids.tolist(),
            'display_limits':[-bound,bound],'poster_state':int(ids[poster]),
            'color_scale':'fixed symmetric logarithmic scale; linthresh=0.01, linscale=0.7, base=10',
            'interpolation':'face mean of saved nodal solutions',
            'new_solves_during_render':0,'generation':json.loads((data/'generation.json').read_text())}

def pde_spectrum(data,out):
    saved=np.load(data/'spectra.npz');tau=float(saved['tau'])
    before=saved['original'][::-1];after=saved['deflated'][::-1]
    x=np.arange(1,len(before)+1)
    fig,ax=plt.subplots(figsize=(5.3,4.7))
    fig.subplots_adjust(left=.18,right=.97,bottom=.16,top=.80)
    ax.semilogy(x,before,c=NAVY,ls='--',lw=2.3,label='Unpreconditioned')
    ax.semilogy(x,after,c=ORANGE,ls='-',lw=2.3,label='RandRAND (both tails)')
    ax.axhline(tau,c='#999999',ls=':',lw=1)
    ax.axvspan(1,500,facecolor=NAVY,alpha=.055)
    ax.axvspan(len(x)-500,len(x),facecolor=ORANGE,alpha=.065)
    ax.set_xlabel('Eigenvalue index (largest first)',fontsize=16)
    ax.set_ylabel('Eigenvalue',fontsize=18)
    ax.set_xlim(1,len(x));ax.set_ylim(before[-1]/1.6,max(before[0],after[0])*2)
    ax.set_xticks([1,2500,5000,7446]);ax.tick_params(labelsize=15)
    ax.yaxis.grid(True,which='major',color='#dddddd',lw=.7)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.28),frameon=False,fontsize=15,
              handlelength=2.5,labelspacing=.35)
    ax.annotate('Large modes',xy=(80,before[79]),xytext=(1700,before[0]*1.45),
                fontsize=12,ha='center',arrowprops={'arrowstyle':'->','color':NAVY,'lw':1})
    ax.annotate('Small modes',xy=(len(x)-20,before[-21]),
                xytext=(4250,before[-1]*4),fontsize=12,ha='center',
                arrowprops={'arrowstyle':'->','color':NAVY,'lw':1})
    save(fig,out)
    return {'full_spectra':True,'N':len(x),'plot_order':'descending',
            'display_scaling':'none; actual eigenvalues of A and E^(1/2) A E^(1/2)',
            'methods':['Unpreconditioned','Randomized Range Deflation'],
            'generation':json.loads((data/'generation.json').read_text())}

def latitude(data,out):
    p,t=mesh_input(data);times=np.linspace(1,99,45)
    def field(tm):
        theta=np.arccos(np.clip(p[:,2],-1,1));bump=np.zeros(len(p))
        for base,freq in zip([np.pi/4,np.pi/2,3*np.pi/4],np.sqrt([2,3,5])):
            center=np.clip(base+.5*np.sin(2*np.pi*freq*tm/100),.1,np.pi-.1)
            bump+=.5+.5*np.tanh((.25-np.abs(theta-center))/.1)
        return 1+59*np.minimum(bump/3,1)
    val=np.array([field(tm) for tm in times]);np.savez_compressed(data/'rendered_field.npz',
        times=times,kappa=val,points=p,triangles=t)
    norm=Normalize(vmin=1,vmax=60);images=[]
    fig=plt.figure(figsize=(5.1,3.4),dpi=160);ax=fig.add_axes([-.09,.01,.93,.89],projection='3d')
    col=sphere(ax,p,t,val[0],norm=norm)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='viridis'),cax=fig.add_axes([.81,.18,.035,.55]))
    cb.set_label(r'Diffusivity $\kappa$',fontsize=12);cb.set_ticks([1,20,40,60])
    title=fig.text(.43,.94,'',ha='center',fontsize=14,color=NAVY)
    for tm,v in zip(times,val):
        col.set_facecolor(plt.get_cmap('viridis')(norm(v[t].mean(axis=1))))
        title.set_text(f'Latitude bands  |  t = {tm:04.1f}');images.append(fig_image(fig))
    plt.close(fig);make_gif(images,out,times,poster=17)
    images[17].crop((65,55,605,535)).save(out/'background_poster.png')
    snapshot=Image.new('RGB',(images[0].width*3,images[0].height),'white')
    for i,j in enumerate([0,22,44]):snapshot.paste(images[j],(i*images[0].width,0))
    snapshot.save(out/'snapshots.png')
    return {'mesh_N':len(p),'formula':'define_kappa_list.m: latitude_banding_eval; Tmax=100',
            'times':times.tolist(),'display_limits':[1,60],'actual_min':float(val.min()),
            'actual_max':float(val.max()),'interpolation':'face mean of three nodal values',
            'new_solves':0,'periodic':False}

def gp_animation(data,out):
    cfg=json.loads((data/'run_config.json').read_text());raw=np.loadtxt(data/'ccpp.csv',delimiter=',')
    idx=np.asarray(cfg['train_indices'],dtype=int)-1
    X=(raw[idx,:4]-np.asarray(cfg['data_stats']['mu_X']))/np.asarray(cfg['data_stats']['sigma_X'])
    # A fixed 120-point principal submatrix, sorted once for visible structure.
    selected=np.arange(120);selected=selected[np.argsort(X[selected,0])];X=X[selected]
    d2=(X[:,None,:]-X[None,:,:])**2
    R=[r for r in rows(data/'training_results.csv') if r['method']=='defl_exact_fresh_oracle']
    matrices=[]
    for r in R:
        ell=np.array([float(r['ell'+str(i)]) for i in range(1,5)])
        A=float(r['signal_variance'])*np.exp(-.5*np.sum(d2/ell**2,axis=2))
        A+=float(r['noise_variance'])*np.eye(len(X));matrices.append(A)
    fig=plt.figure(figsize=(5.1,3.4),dpi=160);ax=fig.add_axes([.17,.10,.55,.80])
    im=ax.imshow(matrices[0],cmap='magma',vmin=0,vmax=max(a.max() for a in matrices),interpolation='nearest')
    ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('120 fixed training points',fontsize=11)
    cb=fig.colorbar(im,cax=fig.add_axes([.77,.18,.035,.55]));cb.set_label('Covariance',fontsize=12)
    title=fig.text(.45,.95,'',ha='center',fontsize=14);images=[]
    for r,A in zip(R,matrices):
        im.set_data(A);title.set_text(f'GP covariance  |  state {int(r["step"]):02d}');images.append(fig_image(fig))
    plt.close(fig);make_gif(images,out,[int(r['step']) for r in R],poster=15)
    images[15].crop((138,45,591,490)).save(out/'background_poster.png')
    np.savez_compressed(data/'rendered_covariance.npz',matrices=matrices,selected_training_positions=selected)
    return {'subset_n':120,'selection':'first 120 saved training positions; fixed sort by feature 1',
            'canonical_method':'defl_exact_fresh_oracle','matrix':'sf2 * ARD_RBF + sn2 * I',
            'n_states':len(R),'new_training_runs':0}

def portfolio_animation(data,out):
    with h5py.File(data/'checkpoint.mat') as f:scale=f['trajectory/scaled/variable_scale'][:].ravel()
    with h5py.File(data/'model.mat') as f:n=int(f['model/asset_count'][0,0])
    files=sorted((data/'systems').glob('*.mat'))
    # More frames during the changing initial iterates; retain the final state.
    selected=np.unique(np.r_[np.arange(30),np.linspace(31,len(files)-1,15).astype(int)])
    weights=[];times=[];max_err=0.
    for i in selected:
        with h5py.File(files[i]) as f:
            w=(f['system/state_after/v'][:].ravel()*scale)[:n];weights.append(w)
            times.append(int(f['system/id'][0,0]))
            max_err=max(max_err,abs(float(w.max())-float(f['system/row/maximum_weight'][0,0])))
    assert max_err<1e-10
    mx=max(abs(np.asarray(weights)).max(),.1)
    cmap=LinearSegmentedColormap.from_list('weights',[ORANGE,'#F5F5F5',BLUE])
    norm=SymLogNorm(linthresh=.01,vmin=-mx,vmax=mx)
    fig=plt.figure(figsize=(5.1,3.4),dpi=160);ax=fig.add_axes([.08,.10,.67,.78])
    im=ax.imshow(weights[0].reshape(16,32),cmap=cmap,norm=norm,interpolation='nearest',aspect='auto')
    ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('512 stocks in fixed model order',fontsize=11)
    cb=fig.colorbar(im,cax=fig.add_axes([.81,.18,.035,.55]));cb.set_label('Weight (symmetric log)',fontsize=11)
    title=fig.text(.46,.95,'',ha='center',fontsize=14);images=[]
    for tm,w in zip(times,weights):
        im.set_data(w.reshape(16,32));title.set_text(f'Portfolio weights  |  ADMM {tm:03d}');images.append(fig_image(fig))
    plt.close(fig);make_gif(images,out,times,poster=5)
    images[5].crop((65,65,613,489)).save(out/'background_poster.png')
    np.savez_compressed(data/'rendered_weights.npz',weights=weights,steps=times)
    return {'n_assets':n,'cached_states':len(files),'frames':len(times),'physical_scale':'checkpoint variable_scale * state_after.v',
            'max_error_against_cached_maximum_weight':max_err,'display':'all assets; signed weights; fixed symmetric-log normalization',
            'context_only':True,'new_optimizer_runs':0}

def ablation(data,out,task):
    ref=data/'ablation_all_stats.mat'
    with h5py.File(ref) as f:
        key='contrast_vals' if task=='contrast' else 'h0_vals'
        x=f[key][:].ravel();N=None
        if task=='mesh_refinement':
            mi=f['mesh_info/N'][:].ravel();N=[int(f[r][0,0]) for r in mi]
    fig,ax=plt.subplots(figsize=(5.5,3.0));fig.subplots_adjust(left=.16,right=.97,bottom=.23,top=.73)
    audit={}
    for key,label,color,style in BASES:
        ys=[]
        for v in x:
            prefix=('contrast_' if task=='contrast' else 'h0_')+str(v).rstrip('0').rstrip('.') if task=='contrast' else 'h0_'+f'{v:g}'
            y=np.loadtxt(data/prefix/(key+'_solver_iterations.csv'),ndmin=1);ys.append(y.mean())
        ax.plot(x,ys,color=color,ls=style,marker='o',ms=4,lw=2,label=label);audit[key]=list(map(float,ys))
    ax.set_ylabel('Mean PCG iterations');ax.set_xscale('log');ax.set_xticks(x)
    ax.set_xticklabels([f'{v:g}' for v in x]);ax.minorticks_off()
    ax.set_xlabel(r'Contrast parameter' if task=='contrast' else r'Mesh edge length $h_0$ (finer $\rightarrow$)')
    if task=='mesh_refinement':ax.invert_xaxis()
    finish(ax,True);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.43),ncol=2,frameon=False)
    save(fig,out)
    return {'x':x.tolist(),'means':audit,'N':N,'aggregation':'arithmetic mean of every cached solve',
            'contrast_note':'configured contrast parameter, not the measured maximum/minimum over this trajectory'}

def gp_iterations(data,out):
    R=rows(data/'solve_results.csv');print('GP columns',list(R[0]))
    key='iterations'
    if key not in R[0]:key='iter' if 'iter' in R[0] else 'pcg_iterations'
    methods=[('unprec','CG',NAVY,'--'),('exact_chol_recycle_once','Frozen Cholesky',GOLD,':'),
             ('defl_sketch_q1_recycle_once','Recycled sketch',ORANGE,'-'),
             ('defl_sketch_q1_fresh_oracle','Fresh sketch',BLUE,'-.')]
    fig,ax=plt.subplots(figsize=(5.6,3.3));fig.subplots_adjust(left=.16,right=.98,bottom=.21,top=.75);audit={}
    for m,label,c,ls in methods:
        r=[r for r in R if r['method']==m];steps=sorted(set(int(x['step']) for x in r))
        y=[np.mean([float(z[key]) for z in r if int(z['step'])==s]) for s in steps]
        ax.plot(steps,y,label=label,color=c,ls=ls,lw=2);audit[m]=dict(steps=steps,mean_iterations=y,total=float(sum(float(z[key]) for z in r)))
    ax.set_xlabel('GP training state');ax.set_ylabel('Mean PCG iterations / RHS');finish(ax)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.39),ncol=2,frameon=False,labelspacing=.2)
    save(fig,out)
    summaries=rows(data/'summary.csv')
    lines=[r'\small\begin{tabular}{lrrr}\toprule Method & Iterations & Setup (s) & Solve (s)\\\midrule']
    names={m:l for m,l,_,_ in methods}
    names['defl_sketch_q1_recycle_once']='Recycled large-mode sketch'
    names['defl_sketch_q1_fresh_oracle']='Fresh large-mode sketch'
    for r in summaries:
        if r['method'] in names:
            lines.append(f"{names[r['method']]} & {int(r['total_iterations']):,} & {float(r['total_setup_time']):.2f} & {float(r['total_solve_time']):.2f}"+r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    (out/'runtime.tex').write_text('\n'.join(lines)+'\n')
    return audit

def spde_table(data,out):
    R=sum([rows(p) for p in sorted(data.glob('*/paper_summary_table.csv'))],[])
    keys=['mean # AMG','mean # Ichol','mean # chol','mean # our'];std=['std # AMG','std # Ichol','std # chol','std # our']
    labels={'ball_surface':'Sphere','koch_snowflake':'Koch','naca0012':'NACA'};aggregates={};wins=0
    for r in R:
        v=[float(r[k]) for k in keys];wins+=int(np.argmin(v)==3)
    summary=[r'\small\setlength{\tabcolsep}{3pt}\begin{tabular}{lrrr}\toprule Geometry & AMG & iChol & Ours\\\midrule']
    for geom in ['ball_surface','koch_snowflake','naca0012']:
        group=[r for r in R if r['Geometry']==geom];a=[np.mean([float(r[k]) for r in group]) for k in keys];aggregates[geom]=a
        summary.append(f'{labels[geom]} & {a[0]:.1f} & {a[1]:.1f} & '+r'\textbf{'+f'{a[3]:.1f}'+r'}\\')
    summary.append(r'\bottomrule\end{tabular}');(out/'summary.tex').write_text('\n'.join(summary)+'\n')
    full=[r'\fontsize{7.8}{10}\selectfont\setlength{\tabcolsep}{4pt}\begin{tabular}{llrrrr}\toprule Geometry & Coefficient field & AMG & iChol & Frozen Chol. & Ours\\\midrule']
    for r in R:
        v=[float(r[k]) for k in keys];best=np.argmin(v);cells=[]
        for i,(k,s) in enumerate(zip(keys,std)):
            cell=f'{float(r[k]):.2f}'+r'$\pm$'+f'{float(r[s]):.2f}'
            cells.append(r'\textbf{'+cell+'}' if i==best else cell)
        full.append(labels[r['Geometry']]+' & '+r['Kappafunction'].replace('_',' ')+ ' & '+' & '.join(cells)+r'\\')
    full.append(r'\bottomrule\end{tabular}');(out/'full.tex').write_text('\n'.join(full)+'\n')
    assert wins==11 and len(R)==13
    return {'cases':len(R),'ours_lowest_mean':wins,'geometry_means':aggregates,'aggregation':'unweighted arithmetic mean across coefficient cases'}

def subspace(data,out):
    R=rows(data/'results.csv');operators=list(dict.fromkeys(r['Z'] for r in R));print('operators',operators)
    fig,axs=plt.subplots(2,2,figsize=(10.4,5.2));fig.subplots_adjust(left=.07,right=.98,bottom=.13,top=.86,wspace=.29,hspace=.52)
    audit=[]
    for col,op in enumerate(operators):
        for kind,c in [('gaussian',NAVY),('sketched_tent_A',BLUE),('sketched_tent_T',ORANGE)]:
            for poly,ls in [('power_iz','--'),('chebyshev','-')]:
                r=[r for r in R if r['Z']==op and r['P0_kind']==kind and r['polynomial']==poly]
                if not r:continue
                r.sort(key=lambda r:int(r['degree']));x=[int(z['degree']) for z in r]
                label={'gaussian':'Gaussian','sketched_tent_A':'A sketch','sketched_tent_T':'B sketch'}[kind]+(' / power' if poly=='power_iz' else ' / Chebyshev')
                for row,key in [(0,'capture_frac_1pct'),(1,'max_residual')]:
                    y=[float(z[key]) for z in r];axs[row,col].plot(x,y,color=c,ls=ls,lw=1.8,label=label)
                audit.append({'operator':op,'kind':kind,'filter':poly,'degree':x})
        axs[0,col].set_title('Original operator A' if col==0 else r'Preconditioned operator $B=R^{-1}AR^{-T}$')
        axs[0,col].set_ylim(-.03,1.03);axs[1,col].set_yscale('log');axs[1,col].set_ylim(.005,1.2)
        for row in range(2):axs[row,col].set_xlabel('Polynomial degree');axs[row,col].set_xticks([0,12,30,50])
    axs[0,0].set_ylabel('Capture fraction');axs[1,0].set_ylabel('Max. projection residual')
    handles,labels=axs[0,1].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.04),ncol=3,frameon=False,fontsize=10)
    # Export each row separately so backup slides retain readable labels.
    for row,name,ylabel in [(0,'capture','Capture fraction'),(1,'residual','Max. residual')]:
        f,aa=plt.subplots(1,2,figsize=(10.4,3.0));f.subplots_adjust(left=.08,right=.98,bottom=.25,top=.68,wspace=.29)
        for col in range(2):
            for line in axs[row,col].lines:
                aa[col].plot(line.get_xdata(),line.get_ydata(),color=line.get_color(),ls=line.get_linestyle(),lw=2,label=line.get_label())
            aa[col].set_xlabel('Polynomial degree');aa[col].set_xticks([0,12,30,50]);aa[col].set_ylabel(ylabel)
            aa[col].set_title('Original operator A' if col==0 else r'Preconditioned operator $B=R^{-1}AR^{-T}$',fontsize=13)
            aa[col].set_ylim(axs[row,col].get_ylim());aa[col].set_yscale(axs[row,col].get_yscale())
        f.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.06),ncol=3,frameon=False,fontsize=12)
        save(f,out,name)
    save(fig,out);return {'series':audit,'retained_degrees':'all recorded; no thinning','selected_initializers':'Gaussian and sketched prolongators','full_results_preserved':True}

def gp_spectrum(data,out):
    R=rows(data/'spectrum_values.csv');S=rows(data/'spectrum_summary.csv');snap='final'
    fig,axs=plt.subplots(1,2,figsize=(10,3.4));fig.subplots_adjust(left=.09,right=.98,bottom=.23,top=.74,wspace=.30)
    methods=[('A','Original',NAVY,'--'),('defl_large','Large modes corrected',ORANGE,'-'),('defl_small','Small modes corrected',BLUE,':')]
    audit={}
    for ax,tail,title in zip(axs,['smallest_abs','largest_abs'],['Small eigenvalues: clustered at noise floor','Large eigenvalues: corrected by deflation']):
        for m,label,c,ls in methods:
            r=[r for r in R if r['snapshot']==snap and r['operator']==m and r['tail']==tail]
            x=[int(z['absolute_rank']) for z in r];y=[float(z['absolute_eigenvalue']) for z in r]
            ax.plot(x,y,label=label,c=c,ls=ls,lw=2);audit[m+tail]=[min(y),max(y)]
        ax.set_title(title,fontsize=12);ax.set_yscale('log');ax.set_xlabel('Eigenvalue rank within tail');ax.set_ylabel('Eigenvalue magnitude')
        if tail=='smallest_abs':
            # Do not enlarge roundoff-level differences in a nearly repeated tail.
            ax.set_yscale('linear');ax.set_ylim(.04,.055);ax.set_yticks([.04,.045,.05,.055])
            ax.axhline(float(r[0]['noise_floor']),color=GREEN,lw=1,ls='-.')
    handles,labels=axs[1].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
    save(fig,out);return {'snapshot':snap,'ideal_deflation':True,'ranges':audit}

def spectrum_illustration(out):
    low=np.geomspace(.0001,.01,8);bulk=np.linspace(.6,1.5,42);original=np.sort(np.r_[low,bulk]);corrected=np.sort(np.r_[np.full(8,.8),bulk])
    fig,ax=plt.subplots(figsize=(4.5,3.1));fig.subplots_adjust(left=.2,right=.98,bottom=.21,top=.72)
    ax.semilogy(np.arange(1,51),original,'o',ms=3,c=NAVY,label='Before deflation')
    ax.semilogy(np.arange(1,51),corrected,'s',ms=3,c=ORANGE,label='After exact deflation')
    ax.set_xlabel('Eigenvalue index');ax.set_ylabel('Eigenvalue');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.47),frameon=False,fontsize=14)
    save(fig,out);return {'schematic':True,'seed':'deterministic analytic spectrum','n':50,'corrected_modes':8,'tau':.8}

def render(task,here):
    data=here/'data';out=here.parents[1]/'assets'/task;out.mkdir(parents=True,exist_ok=True)
    for record in json.loads((here/'inputs.json').read_text()):
        assert hashlib.sha256((here/record['copy']).read_bytes()).hexdigest()==record['sha256'],record['copy']
    if task=='latitude_banding':audit=latitude(data,out)
    elif task=='sphere_mesh':audit=sphere_mesh(data,out)
    elif task=='pde_solution':audit=pde_solution(data,out)
    elif task=='pde_spectrum':audit=pde_spectrum(data,out)
    elif task=='gp_animation':audit=gp_animation(data,out)
    elif task=='portfolio_animation':audit=portfolio_animation(data,out)
    elif task in ['contrast','mesh_refinement']:audit=ablation(data,out,task)
    elif task in ['case_iterations','long_time']:
        fig,ax=plt.subplots(figsize=(5.5,3.6));fig.subplots_adjust(left=.16,right=.98,bottom=.20,top=.77)
        folder=data if task=='case_iterations' else data/'Tstep_600'
        audit=trace(ax,folder);save(fig,out)
    elif task=='gp_iterations':audit=gp_iterations(data,out)
    elif task=='spde_table':audit=spde_table(data,out)
    elif task=='subspace_quality':audit=subspace(data,out)
    elif task=='gp_spectrum':audit=gp_spectrum(data,out)
    elif task=='spectrum_illustration':audit=spectrum_illustration(out)
    else:raise ValueError(task)
    (here/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Rendered',task,flush=True)
