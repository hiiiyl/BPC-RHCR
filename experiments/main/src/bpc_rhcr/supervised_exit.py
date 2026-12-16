"""Selective recovery on top of the frozen SP-Gated decision."""
from dataclasses import replace
from itertools import islice
import numpy as np

from .confidence_risk import stream_seed, upper_bound
from .continuous_risk import advance_grid_particles, reconstruct_dynamics
from .exit_integration import trace_tick
from .recurrence import components, joint_options


def model(args, grid, cfg, seed, count):
    rng = np.random.default_rng(seed)
    belief = reconstruct_dynamics(grid, args['telemetry'], args['commands'], args['now'],
                                  samples=count, seed=int(rng.integers(2**63)), config=cfg)
    return belief, rng.random((2, count, belief.agent_count))


def assess(grid, cfg, particles, refs, flags, members, goals, structure=()):
    belief, draws = particles
    grid_state, pos, vel = belief.grid_positions, belief.positions, belief.velocities
    n, fleet = pos.shape[:2]
    left, right = np.triu_indices(fleet, 1)
    initial = np.linalg.norm(pos[:,left]-pos[:,right], axis=2)
    initial_close = initial < cfg.close_distance
    component_edges = np.isin(left,members) & np.isin(right,members)
    old = initial_close & component_edges
    entry = np.zeros(n,bool)
    severe = entry.copy()
    contact = entry.copy()
    escalation = entry.copy()
    grid_conflict = entry.copy()
    grid_by_step = []
    duration = np.zeros(n)
    last_close = np.zeros(n)
    previous_close = initial_close
    previous_contact = initial <= 2*cfg.robot_radius
    for tick, (row,mask) in enumerate(zip(refs,flags)):
        grid_state, conflicts, _ = advance_grid_particles(grid,grid_state,row,mask,draws[tick],.25)
        grid_conflict |= conflicts
        grid_by_step.append(int(grid_conflict.sum()))
        targets = np.ascontiguousarray(np.where(np.asarray(mask)[None,:,None],pos,(grid_state+.5)*cfg.cell_size))
        pos,vel,events,spent,last,distances=trace_tick(pos,vel,targets,grid,cfg.control_dt,
            cfg.substeps_per_planning_step,cfg.cell_size,cfg.v_max,cfg.a_max,cfg.robot_radius,
            cfg.Kp,cfg.Kd,cfg.close_distance,initial,old,previous_close,previous_contact,
            tick*cfg.substeps_per_planning_step)
        entry |= events[:,0]
        contact |= events[:,1]
        severe |= events[:,2]
        escalation |= events[:,3]
        duration += spent
        last_close=np.maximum(last_close,last)
    remaining=np.zeros(n)
    for i,j,a,b in structure:
        unchanged=(grid_state[:,i]==a).all(1) & (grid_state[:,j]==b).all(1)
        exchanged=(grid_state[:,i]==b).all(1) & (grid_state[:,j]==a).all(1)
        remaining+=unchanged | exchanged
    gain = np.where(old,distances-initial,np.inf).min(1)
    had = old.any(1)
    harm = entry | contact | severe | escalation
    safe_exit = had & (last_close <= len(refs)*cfg.planning_step_duration-.25)
    return dict(samples=n, remaining_edges=float(remaining.mean()), grid_by_step=grid_by_step, entry=int(entry.sum()), contact=int(contact.sum()), intrusion=int(severe.sum()),
                escalation=int(escalation.sum()), harm=int(harm.sum()), grid=int(grid_conflict.sum()),
                harm_upper=upper_bound(int(harm.sum()),n),grid_upper=upper_bound(int(grid_conflict.sum()),n),
                stable_exits=int(safe_exit.sum()),existing=int(had.sum()),
                mean_exit_time=float(last_close[safe_exit].mean()) if safe_exit.any() else None,
                exposure=float(duration.mean()), separation_gain=float(gain[had].mean()) if had.any() else 0.,
                residual=float(np.linalg.norm(grid_state[:,members]-np.asarray(goals)[list(members)],axis=2).sum(1).mean()))


def select(decision,args,history,grid,cfg,seed,exit_enabled):
    pending=getattr(history,'pending_exits',[])
    verified=[]
    for item in pending[:]:
        for row in history.rows:
            if row.step<=item['seen']:continue
            item['seen']=row.step
            clear=not any(tuple(e) in item['edges'] for e in row.edges)
            item['clear']=item['clear']+1 if clear else 0
            item['progress']|=any(row.tasks[i]!=t or row.distances[i]<d for i,t,d in
                                  zip(item['members'],item['tasks'],item['distances']))
        if (item['clear']>=3 and item['progress']) or item['seen']-item['issued']>=20:
            verified.append(dict(issued=item['issued'],seen=item['seen'],members=item['members'],
                                 grid_progress=bool(item['progress'] and item['clear']>=3)))
            pending.remove(item)
    if verified:
        decision=replace(decision,diagnostics=dict(decision.diagnostics,v3_followup=verified))
    paths=args['paths']
    starts=tuple(p[0] for p in paths)
    snap=args['telemetry']
    left,right=np.triu_indices(len(paths),1)
    near=np.linalg.norm(snap.positions[left]-snap.positions[right],axis=1)<cfg.close_distance
    edges=list(zip(left[near].tolist(),right[near].tolist()))
    recurring=[c for c in history.active() if all(t==history.rows[-1].tasks[i] for i,t in zip(c.members,c.tasks))]
    for c in recurring:
        edges.extend(c.edges)
    if len(history.rows) >= 6:
        rows=list(history.rows)
        last=rows[-1]
        for i,t in enumerate(last.tasks):
            if t is None or any(r.tasks[i]!=t for r in rows):
                continue
            stagnant=all(r.positions[i]==last.positions[i] for r in rows)
            filtered=sum(r.interventions[i] for r in rows)>=4
            if stagnant or filtered:
                for j,p in enumerate(last.positions):
                    if j!=i and np.linalg.norm(np.asarray(p)-last.positions[i])<=1.5:
                        edges.append(tuple(sorted((i,j))))
    if not edges:
        return decision,paths
    members=next(iter(components(edges)))
    hazard=bool(near.any())
    info=dict(members=members,anchor=snap.capture_step,hazard=hazard,status='unresolved',candidates=[])
    if hazard and not exit_enabled and not recurring and len(edges)==int(near.sum()):
        return decision,paths
    def finish(d,p):
        return replace(d,diagnostics=dict(d.diagnostics,v3=info)),p
    base_refs=decision.references[:2]
    base_flags=decision.holds[:2]
    horizon=len(base_refs)
    frozen=(base_refs,base_flags)
    search=model(args,grid,cfg,stream_seed(seed,args['now'],81),128)
    structure=[(i,j,*[snap.grid_positions[k] for k in (i,j)]) for i,j in sorted(set(edges)) if i in members and j in members]
    def score(p,action):
        return assess(grid,cfg,p,*action,members,args['goals'],structure)
    base=score(search,frozen)
    waiting=(base_refs,tuple(tuple(True if i in members else flag for i,flag in enumerate(row)) for row in base_flags))
    comparison=score(search,waiting) if hazard and exit_enabled else base
    def eligible(s,b):
        if s['harm_upper']>.05 or s['grid_upper']>.25:
            return False
        if hazard and exit_enabled:
            return (s['existing']>0 and upper_bound(s['existing']-s['stable_exits'],s['existing'])<.5 and s['separation_gain']>0
                    and s['exposure']+1e-6<b['exposure'])
        return (s['existing']==0 and s['remaining_edges']<=b['remaining_edges'] and
                s['residual']+.125<b['residual'] and s['exposure']==0)
    options=joint_options(grid,starts,args['goals'],members)
    def rank(s,action):
        changes=sum(x!=y or u!=v for ar,br,af,bf in zip(action[0],frozen[0],action[1],frozen[1])
                    for x,y,u,v in zip(ar,br,af,bf))
        return (s['contact']+s['intrusion'],s['escalation'],s['exposure'],-s['separation_gain'],
                -s['stable_exits'],s['remaining_edges'],s['residual'],changes)
    best=None
    if hazard and exit_enabled and eligible(base,comparison):
        best=(rank(base,frozen),frozen)
    for target in islice(options,12):
        refs=tuple(tuple(target.get(i,r) for i,r in enumerate(row)) for row in base_refs)
        holds=tuple(tuple((target[i]==starts[i]) if i in target else flag for i,flag in enumerate(row)) for row in base_flags)
        action=refs,holds
        s=score(search,action)
        passed=eligible(s,comparison) and (not hazard or s['exposure']<=base['exposure']+1e-8)
        info['candidates'].append(dict(targets=list(target.items()),metrics=s,eligible=passed))
        priority=rank(s,action)
        if passed and (best is None or priority<best[0]):
            best=priority,action
    info['search_reference']=comparison
    info['nominal']=base
    if best is None:
        return finish(decision,paths)
    audit=model(args,grid,cfg,stream_seed(seed,args['now'],82),256)
    s,b=score(audit,best[1]),score(audit,frozen)
    info.update(audit=s,audited_nominal=b)
    reference=score(audit,waiting) if hazard and exit_enabled else b
    info['audited_reference']=reference
    if not eligible(s,reference) or (hazard and s['exposure']>b['exposure']+1e-8):
        return finish(decision,paths)
    if best[1]==frozen:
        info['status']='audited_nominal_exit'
        return finish(decision,paths)
    refs,holds=best[1]
    edited=tuple((starts[i],*(row[i] for row in refs)) if i in members else p for i,p in enumerate(paths))
    indices=tuple(tuple(j+1 if i in members else x for i,x in enumerate(row)) for j,row in enumerate(decision.indices[:horizon]))
    if history.rows:
        row=history.rows[-1]
        pending.append(dict(issued=args['now'],seen=args['now'],members=members,edges=set(map(tuple,edges)),
                            tasks=[row.tasks[i] for i in members],distances=[row.distances[i] for i in members],
                            clear=0,progress=False))
        history.pending_exits=pending
    info['status']='issued' 
    return finish(replace(decision,references=refs,holds=holds,indices=indices,selected_horizon=horizon,
                          changed_agents=members,continuous_forecast=None,
                          discrete_risks={h:s['grid_by_step'][h-1]/256 for h in range(1,horizon+1)},
                          feasible=True),edited)
