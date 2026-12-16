"""Substep-level exit observations for the original batched swept actuator."""
import numpy as np
from numba import njit
from .continuous_risk_fast import integrate_batch


@njit(cache=True)
def trace_tick(pos,vel,targets,grid,dt,substeps,cell,speed,accel,radius,kp,kd,near,
               initial,old,within,contacting,offset):
    n,fleet=pos.shape[:2]
    events=np.zeros((n,4),np.bool_)
    exposure=np.zeros(n)
    last=np.zeros(n)
    distances=initial.copy()
    for step in range(substeps):
        before=pos
        pos,vel,hits,close,obs,bounds,_,_=integrate_batch(pos,vel,targets,grid,cell,dt,1,
                                      speed,accel,radius,kp,kd,near,True,False)
        for sample in range(n):
            pair=0
            for i in range(fleet):
                events[sample,2]|=obs[sample,i] or bounds[sample,i]
                for j in range(i+1,fleet):
                    x=pos[sample,i,0]-pos[sample,j,0]
                    y=pos[sample,i,1]-pos[sample,j,1]
                    squared=x*x+y*y
                    distances[sample,pair]=np.sqrt(squared)
                    if close[sample,pair]:
                        events[sample,0]|=not within[sample,pair]
                        events[sample,1]|=hits[sample,pair] and not contacting[sample,pair]
                        exposure[sample]+=dt
                        if old[sample,pair]:last[sample]=(offset+step+1)*dt
                        base=initial[sample,pair]
                        if base<near:
                            ax=before[sample,i,0]-before[sample,j,0]
                            ay=before[sample,i,1]-before[sample,j,1]
                            dx,dy=x-ax,y-ay
                            length=dx*dx+dy*dy
                            t=min(1.,max(0.,-(ax*dx+ay*dy)/length)) if length>0 else 0.
                            events[sample,3]|=(ax+t*dx)**2+(ay+t*dy)**2 < max(0.,base-1e-6)**2
                    within[sample,pair]=squared<near*near
                    contacting[sample,pair]=squared<=(2*radius)**2
                    pair+=1
    return pos,vel,events,exposure,last,distances
