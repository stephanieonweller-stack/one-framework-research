"""3-D incompressible periodic Navier–Stokes, pseudospectral RK4 with 2/3 dealiasing.
Scientific illustration: finite-time, finite-grid numerical experiment (not a proof).
Two primitive ONE helical Fourier waves, with/without an independent axial wave.
"""
import numpy as np
from scipy.fft import fftn, ifftn, fftfreq
from scipy.ndimage import map_coordinates
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter, FuncAnimation
import json, time

OUT=Path('/mnt/data/navier_beat_test')
N=36
nu=0.001
DT=0.0025
STEPS=144
STORE_EVERY=8
TWOPI=2*np.pi
f=fftfreq(N)*N
kx,ky,kz=np.meshgrid(f,f,f,indexing='ij')
k=np.array([kx,ky,kz])
k2=kx*kx+ky*ky+kz*kz
mask=((np.abs(kx)<N/3)&(np.abs(ky)<N/3)&(np.abs(kz)<N/3))
invk2=np.zeros_like(k2,float)
invk2[k2>0]=1/k2[k2>0]
L=-nu*(TWOPI**2)*k2
xx=np.arange(N)/N
X,Y,Z=np.meshgrid(xx,xx,xx,indexing='ij')
idx=lambda a,b,c:(a%N,b%N,c%N)

def initial(axial_amp):
    q1=TWOPI*(2*X+3*Y)
    q2=TWOPI*(3*X+5*Y)
    U=np.zeros((3,N,N,N),dtype=float)
    e1=np.array([-3,2,0])/np.sqrt(13)
    e2=np.array([-5,3,0])/np.sqrt(34)
    for j in range(3):
        U[j] = e1[j]*np.cos(q1) + e2[j]*np.cos(q2)
    U[2]+=np.sin(q1)+np.sin(q2)
    if axial_amp:
        U[0] += axial_amp*np.cos(TWOPI*Z)
        U[1] += axial_amp*np.sin(TWOPI*Z)
    return fftn(U,axes=(1,2,3),norm='forward')*mask[None,:,:,:]

def project(Uh):
    dot=kx*Uh[0]+ky*Uh[1]+kz*Uh[2]
    out=Uh-k*dot[None,:,:,:]*invk2[None,:,:,:]
    out[:,0,0,0]=0
    return out*mask[None,:,:,:]

def vort_hat(Uh):
    return 1j*TWOPI*np.array([
        ky*Uh[2]-kz*Uh[1],
        kz*Uh[0]-kx*Uh[2],
        kx*Uh[1]-ky*Uh[0]
    ])

def rhs(Uh):
    U=np.real(ifftn(Uh,axes=(1,2,3),norm='forward'))
    wh=vort_hat(Uh)
    omega=np.real(ifftn(wh,axes=(1,2,3),norm='forward'))
    cross=np.array([
        U[1]*omega[2]-U[2]*omega[1],
        U[2]*omega[0]-U[0]*omega[2],
        U[0]*omega[1]-U[1]*omega[0]])
    return project(fftn(cross,axes=(1,2,3),norm='forward'))+L[None,:,:,:]*Uh

def trilerp(U,pos):
    # Positions shape (n,3) in [0,1); periodic trilinear interpolation for tracer display.
    coords=pos.T*N
    return np.array([map_coordinates(U[j],coords,order=1,mode='grid-wrap') for j in range(3)]).T

def simulate(axial_amp):
    Uh=project(initial(axial_amp))
    rng=np.random.default_rng(20261008)
    traces=np.empty((660,3))
    traces[:,0]=rng.uniform(0.12,0.88,660)
    traces[:,1]=(0.43 + rng.normal(0,0.012,660))%1
    traces[:,2]=(0.37 + rng.normal(0,0.028,660))%1
    times=[]; energies=[]; dissipations=[]; divnorm=[]
    beat=[]; summ=[]; parent1=[]; parent2=[]; phases=[]
    frames=[]; tracer_frames=[]
    for s in range(STEPS+1):
        if s%STORE_EVERY==0:
            U=np.real(ifftn(Uh,axes=(1,2,3),norm='forward'))
            wh=vort_hat(Uh)
            W=np.real(ifftn(wh,axes=(1,2,3),norm='forward'))
            wmag=np.sqrt(np.sum(W*W,axis=0))
            vort_slice=wmag[:,:,N//4]
            E=0.5*np.mean(np.sum(U*U,axis=0))
            diss=nu*np.sum((TWOPI**2)*k2[None,:,:,:]*np.abs(Uh)**2).real
            kdot=kx*Uh[0]+ky*Uh[1]+kz*Uh[2]
            dnorm=np.sqrt(np.sum(np.abs(kdot)**2))
            b=Uh[2,1,2,0]
            l=Uh[2,2,3,0]
            up=Uh[2,3,5,0]
            K=-2*np.pi*(1/np.sqrt(13)-1/np.sqrt(34))
            source=K*up*np.conj(l)
            phi=np.angle(b/source) if abs(b)>1e-12 and abs(source)>1e-12 else np.nan
            times.append(s*DT); energies.append(E); dissipations.append(diss); divnorm.append(dnorm)
            beat.append(b);summ.append(Uh[2,5,8,0]);parent1.append(l);parent2.append(up);phases.append(phi)
            frames.append(vort_slice.astype(np.float32))
            tracer_frames.append(traces.copy().astype(np.float32))
        if s==STEPS: break
        k1=rhs(Uh)
        k2r=rhs(Uh+0.5*DT*k1)
        k3r=rhs(Uh+0.5*DT*k2r)
        k4=rhs(Uh+DT*k3r)
        Unext=project(Uh+DT*(k1+2*k2r+2*k3r+k4)/6)
        # Approximate Heun tracer integration, informational visualization only.
        Ustart=np.real(ifftn(Uh,axes=(1,2,3),norm='forward'))
        vstart=trilerp(Ustart,traces)
        prediction=(traces+DT*vstart)%1
        Uend=np.real(ifftn(Unext,axes=(1,2,3),norm='forward'))
        vend=trilerp(Uend,prediction)
        traces=(traces+DT*(vstart+vend)/2)%1
        Uh=Unext
    return dict(times=np.array(times),energy=np.array(energies),diss=np.array(dissipations),div=np.array(divnorm),
                beat=np.array(beat),summ=np.array(summ),parent1=np.array(parent1),parent2=np.array(parent2),
                phase=np.array(phases),vort=np.array(frames),tracers=np.array(tracer_frames),
                nu=nu,axial_amp=axial_amp)

t0=time.time()
plain=simulate(0.0)
print('plane completed in',round(time.time()-t0,2),'s',flush=True)
axial=simulate(0.55)
print('axial completed in',round(time.time()-t0,2),'s',flush=True)

# Validate energy law using quadrature (discrete finite-grid RK4, residual normally small).
from scipy.integrate import cumulative_trapezoid
report={}
for name,run in [('planar',plain),('axial',axial)]:
    budget=run['energy'][0]-cumulative_trapezoid(run['diss'],run['times'],initial=0)
    err=float(np.max(np.abs(budget-run['energy'])))
    relerr=err/run['energy'][0]
    # Short-time beat derivative (complex Fourier mode) compared with the exact analytic value
    predicted=-(np.pi/2)*(1/np.sqrt(13)-1/np.sqrt(34))
    estimated=(run['beat'][1]-run['beat'][0])/(STORE_EVERY*DT)
    report[name]=dict(energy_initial=float(run['energy'][0]),energy_final=float(run['energy'][-1]),
       relative_energy_budget_error=float(relerr),max_divergence_coefficient=float(max(run['div'])),
       beat_initial=float(abs(run['beat'][0])),beat_final_real_cos_amplitude=float(2*abs(run['beat'][-1])),
       sum_final_real_cos_amplitude=float(2*abs(run['summ'][-1])),
       beat_complex_initial_derivative_prediction=float(predicted),
       beat_complex_initial_slope_secant_real=float(estimated.real),
       phase_deg_at_first_report=float(np.degrees(run['phase'][1])),
       phase_deg_at_final=float(np.degrees(run['phase'][-1])),
       axial_amplitude=name=='axial' and 0.55 or 0.)
    np.savez_compressed(OUT/f'{name}_data.npz',**run)

# Scientific diagnostic plots
plt.rcParams.update({'font.size':10, 'font.family':'DejaVu Sans'})
fig,axes=plt.subplots(2,2,figsize=(11.4,8.3),constrained_layout=True)
for name,run,co in [('No axial mode',plain,'#2369ab'),('Axial mode A=0.55',axial,'#d35b36')]:
    t=run['times']
    axes[0,0].plot(t,2*np.abs(run['beat']),lw=2,label=name)
    axes[0,1].plot(t,2*np.abs(run['summ']),lw=2,label=name)
    axes[1,0].plot(t,run['energy']/run['energy'][0],lw=2,label=name)
    axes[1,1].plot(t[1:],np.degrees(np.unwrap(run['phase'][1:])),lw=2,label=name)
for ax in axes.ravel():ax.grid(True,alpha=.22);ax.legend(fontsize=9)
axes[0,0].set_title('Beat child (1,2,0)');axes[0,0].set_ylabel('2 |û_z| (real-cosine equivalent)')
axes[0,1].set_title('Sum child (5,8,0)');axes[0,1].set_ylabel('2 |û_z|')
axes[1,0].set_title('Kinetic energy / initial kinetic energy');axes[1,0].set_ylabel('E(t)/E(0)')
axes[1,1].set_title('Beat phase relative to generating parent product');axes[1,1].set_ylabel('Unwrapped relative phase (degrees)')
for ax in axes[1,:]:ax.set_xlabel('Navier–Stokes time')
fig.suptitle('ONE prime-mode Navier–Stokes experiment · ν = 0.001 · 36³ Fourier grid',fontsize=14)
fig.savefig(OUT/'mode_diagnostics.png',dpi=155)
plt.close(fig)

# Animated visualization of actual Navier–Stokes velocity-derived vorticity and transported passive tracers.
fig,axs=plt.subplots(2,2,figsize=(10.5,9.5),constrained_layout=True)
allv=max(float(plain['vort'].max()),float(axial['vort'].max()))
artists=[]
for col,(name,run) in enumerate([('Two prime parents · no axial mode',plain),('Same parents + axial mode',axial)]):
    a=axs[0,col]
    image=a.imshow(run['vort'][0].T,origin='lower',extent=[0,1,0,1],cmap='magma',vmin=0,vmax=allv,interpolation='bilinear')
    a.set_title(name,fontsize=11);a.set_xlabel('x');a.set_ylabel('y')
    scat=axs[1,col].scatter(run['tracers'][0,:,0],run['tracers'][0,:,1],s=3,
                             c=run['tracers'][0,:,2],cmap='viridis',vmin=0,vmax=1,alpha=.85)
    axs[1,col].set(xlim=(0,1),ylim=(0,1),xlabel='x',ylabel='y')
    axs[1,col].set_title('Advected tracer ribbon (color = axial z)',fontsize=11)
    axs[1,col].set_aspect('equal')
    artists.append((image,scat,run))
cb=fig.colorbar(artists[0][0],ax=list(axs[0,:]),shrink=.8,label='|vorticity| at z = 0.25')
fig.suptitle('Numerically evolving 3D incompressible fluid · t = 0.000',fontsize=14)

def update(i):
    for im,sc,run in artists:
        im.set_data(run['vort'][i].T)
        sc.set_offsets(run['tracers'][i,:,:2])
        sc.set_array(run['tracers'][i,:,2])
    fig.suptitle(f'Numerically evolving 3D incompressible fluid · t = {plain["times"][i]:.3f}',fontsize=14)
    return [x for pair in artists for x in pair[:2]]
ani=FuncAnimation(fig,update,frames=len(plain['times']),interval=200,blit=False)
ani.save(OUT/'fluid_motion.gif',writer=PillowWriter(fps=5),dpi=100)
update(len(plain['times'])-1)
fig.savefig(OUT/'fluid_final_snapshot.png',dpi=140)
plt.close(fig)
with open(OUT/'numerical_checks.json','w') as f:json.dump(report,f,indent=2)
print(json.dumps(report,indent=2),flush=True)
print('total_elapsed_seconds',round(time.time()-t0,2))
print('OUTPUT FILES',[(p.name,p.stat().st_size) for p in OUT.iterdir() if p.is_file()])
