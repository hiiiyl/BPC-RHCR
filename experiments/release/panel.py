"""End-of-step physical task release. Grid and body-triggered panels."""
import csv
import gzip
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
os.environ["RCSR_REPO_ROOT"] = str(REPO / "upstream")
os.environ["NUMBA_CACHE_DIR"]=str(HERE/"jit")
sys.path.insert(0, str(REPO / "experiments/confirmation/scripts"))
import quality_experiment as quality
import upgrade_experiment as sim


class ReleaseReplay(sim.SweptPhysicalReplay):
    def __init__(self, env, config):
        super().__init__(env, config)
        env.actuator = self
        self.pending = None

    def advance_before_release(self, step, endpoints, holds):
        assert self.pending is None
        result = super().execute(step, endpoints, holds)
        self.pending = (step, tuple(endpoints), tuple(holds), result)

    def execute(self, step, endpoints, holds):
        saved_step, saved_endpoints, saved_holds, result = self.pending
        assert (step,tuple(endpoints),tuple(holds)) == (saved_step,saved_endpoints,saved_holds)
        self.pending = None
        return result


class ReleaseEnv(sim.ReceiptTapeEnv):
    def _execute_controlled_step(self, *args, hold_mask, **kwargs):
        self.release_holds = hold_mask
        return super()._execute_controlled_step(*args, hold_mask=hold_mask, **kwargs)

    def _execute_reserved_step(self, next_positions):
        self.actuator.advance_before_release(self.step_id, next_positions, self.release_holds)
        super()._execute_reserved_step(next_positions)

    def _target_reached(self, drone_idx, target):
        size = self.actuator.config.cell_size
        x,y = self.actuator.positions[drone_idx]
        tx,ty = target.position
        return math.hypot(x-(tx+.5)*size,y-(ty+.5)*size) <= self.config.goal_radius*size



from contextlib import ExitStack
from itertools import product
from dataclasses import replace
class Region(sim.PosteriorServiceAllocator):
    def allocate(self,buildings,positions,*args,**kwargs):
        self.marginals=[{tuple(x):1.} for x in positions]
        return super().allocate(buildings,positions,*args,**kwargs)
def run(case):
    seed,fleet,delay,mode,label=case
    horizon=240 if mode=='matched' else 1000
    tape=HERE/'tapes'/f'n{fleet}_s{seed}.json'
    name=f'{mode}_{label}_{seed}_{fleet}_{delay}.json.gz'
    if (HERE/'raw'/name).exists():return name
    arm=dict(Guard='SP-Guard',Stock='SP',Region='SP-Alloc',Direct='SP-Alloc',Gate='SP-Gated')[label]
    cfg=sim.ServicePrefixConfig(late_recovery=True,min_residual_gain=.125)
    with ExitStack() as st:
        if mode=='body':
            st.enter_context(patch.object(sim,'ReceiptTapeEnv',ReleaseEnv))
            st.enter_context(patch.object(sim,'SweptPhysicalReplay',ReleaseReplay))
        if label=='Region':st.enter_context(patch.object(sim,'PosteriorServiceAllocator',Region))
        result=sim.run_episode(seed,fleet,delay,arm,horizon,tape,quality=True,record_commands=True,service_config=cfg)
    assert len(result['commands'])==horizon and sum(c['issued'] for c in result['cycles'])==horizon
    assert result['tape_sha256']==sim.load_tape(tape)[0]['metadata']['payload_sha256']
    if mode=='body':validate(result,tape,horizon,name)
    result.update(label=label,mode=mode)
    quality.save_episode(HERE/'raw'/name,result)
    return name
def validate(result,tape,horizon,name):
    # Validate every release flag by independently replaying the recorded commands.
    initial=json.loads(tape.read_bytes())
    goals=[r["position"] for r in initial["initial_state"]["initial_targets"]]+initial["target_replacement_sequence"]
    import numpy as np
    pos=np.array(initial["initial_state"]["uav_positions"],float)+.5
    vel=np.zeros_like(pos)
    count = 0
    for cmd in result["commands"]:
        waypoint=np.where(np.array(cmd["holds"])[:,None],pos,np.array(cmd["after"])+.5)
        for _ in range(20):
            acc=8*(waypoint-pos)-2.5*vel
            acc*=np.minimum(1.,3/np.maximum(1e-30,np.linalg.norm(acc,axis=1,keepdims=True)))
            vel+=acc*.05
            vel*=np.minimum(1.,1.8/np.maximum(1e-30,np.linalg.norm(vel,axis=1,keepdims=True)))
            pos+=vel*.05
        expected=[i for i,t in enumerate(cmd["receipt"]["tasks"]) if t is not None and
                  math.hypot(*(pos[i]-(np.array(goals[t])+.5)))<=1.]
        assert expected == sorted(cmd["completed_agents"]), (name,cmd["step"])
        count+=len(expected)
    assert count == len(result["responses"]) == round(result["throughput"]*horizon)
if __name__=='__main__':
    quality.activate_upstream()
    for sub in ('raw','tapes','jit'):(HERE/sub).mkdir(exist_ok=True)
    jobs=[]
    for s in range(312000,312012):
        for mode in ('body','grid'):
            for a in (['Guard','Direct','Gate'] if mode=='body' else ['Guard','Stock','Region','Direct','Gate']):
                jobs.append((s,12,4,mode,a))
    jobs+=list(product(range(143000,143012),(6,12,18),(2,4,6),['matched'],['Direct']))
    protocol=dict(jobs=jobs,primary='Gate minus Guard and Gate minus Direct, throughput and unsafe step percentage. Long arms: 1000 steps, matched: 240. Exploratory paired seed bootstrap 20000, pointwise 95%, RNG 312099. No tuning.')
    path=HERE/'design.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(protocol))
    else:path.write_text(json.dumps(protocol,indent=1))
    for s,n,d,m,a in jobs:
        t=HERE/'tapes'/f'n{n}_s{s}.json'
        if t.exists():continue
        if m=='matched':sim.write_tape(t,sim.build_tape(s,sim.config_for(s,n,240)))
        else:sim.write_tape(t,sim.build_tape(s,sim.config_for(s,n,1000)))
    with ProcessPoolExecutor(13) as pool:
        for i,x in enumerate(pool.map(run,jobs)):print(i+1,x,flush=True)
