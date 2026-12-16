"""Original-policy matched telemetry, parameter calibration and separate confidence variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict,replace
from functools import lru_cache,partial
from itertools import product
from pathlib import Path
import json,os
from unittest.mock import patch
from time import perf_counter
os.environ.setdefault('RCSR_REPO_ROOT',str(Path(__file__).resolve().parents[2]/'RCSR-RHCR-main'))
from quality_experiment import save_episode,read_episode
import upgrade_experiment as sim
import numpy as np
from scipy.stats import beta
from hashlib import sha256

OUT=sim.ROOT/'results/final-revision'
BASE=sim.ServicePrefixConfig(late_recovery=True,min_residual_gain=.125)
SEEDS={'fair':range(131000,131010),'cal':range(132000,132002),'test':range(133000,133005)}
ARMS={'fair':['A','B','C','AllocGuard','PrefixStock'],
      'cal':['C','CP128','CP256','Budget025','Budget10','Win625','Savings2','Gain05','Candidates5'],
      'test':['C','CP128','CP256','Mild','Moderate']}
@lru_cache(None)
def upper(k,n):
    return 1. if k==n else float(beta.ppf(.95,k+1,n-k))

class Confidence(sim.ServicePrefixController):
    def _feasible(self,discrete,physical,horizon):
        n=physical.samples
        k=round(n*physical.at(horizon).unsafe_probability)
        return discrete.discrete_risks[horizon]<=self.config.discrete_budget and upper(k,n)<=self.config.continuous_budget

def config(arm):
    cfg=BASE
    if arm in ('CP128','CP256','Mild','Moderate'):
        cfg=replace(cfg,dynamics_samples=128 if arm!='CP256' else 256,verify_samples=256)
    options={'Budget025':dict(continuous_budget=.025),'Budget10':dict(continuous_budget=.10),
             'Gain05':dict(min_service_gain=.05),'Candidates5':dict(max_candidates=5)}
    return replace(cfg,**options.get(arm,{}))

def execute(job):
    panel,seed,n,d,arm,steps,digest=job
    out=OUT/panel
    dest=out/'episodes'/f'n{n}_d{d}_s{seed}_{arm}.json.gz'
    tape=out/'tapes'/f'n{n}_s{seed}.json'
    tape_hash=sim.load_tape(tape)[0]['metadata']['payload_sha256']
    if dest.exists():
        read_episode(dest,(seed,n,d,arm),steps,digest,tape_hash)
        return
    runtime={'A':'RCSR','B':'SP-Guard','AllocGuard':'SP-Guard','PrefixStock':'SP'}.get(arm,'SP-Gated')
    cfg=config(arm)
    plant=sim.DynamicsAwareConfig()
    if arm in ('Mild','Moderate'):
        caps=json.loads((OUT/'plant_caps.json').read_text())
        plant=replace(plant,dynamics=replace(plant.dynamics,v_max=caps[arm]))
    times={}
    def timed(label,fun):
        def call(*args,**kwargs):
            t=perf_counter()
            try:return fun(*args,**kwargs)
            finally:times[label]=times.get(label,0.)+(perf_counter()-t)*1000
        return call
    with ExitStack() as stack:
        for obj,method,label in [(sim.Capture,'estimate','state'),(sim.ReceiptTapeEnv,'_allocate_idle','allocation'),(sim.RCSRBaselineCommands,'choose','native_reference'),(sim.ServicePrefixController,'plan','prefix_inclusive'),(sim,'history_for_control','history'),(sim.RHCRAdapted,'plan','nominal_routes')]:
            stack.enter_context(patch.object(obj,method,timed(label,getattr(obj,method))))
        if arm=='AllocGuard':stack.enter_context(patch.object(sim,'PAIRED_ARMS',sim.PAIRED_ARMS|{runtime}))
        if cfg.verify_samples:stack.enter_context(patch.object(sim,'ServicePrefixController',Confidence))
        if arm in ('Win625','Savings2'):
            stack.enter_context(patch.object(sim,'PairedServiceAllocator',partial(sim.PairedServiceAllocator,**({'min_win_fraction':.625} if arm=='Win625' else {'min_savings':2.}))))
        data=sim.run_episode(seed,n,d,runtime,steps,tape,record_commands=True,quality=True,controller_config=plant,service_config=cfg)
    data.update(arm=arm,runtime=runtime,protocol_sha256=digest,module_ms=times)
    save_episode(dest,data)
    read_episode(dest,(seed,n,d,arm),steps,digest,tape_hash)

def main(panel):
    out=OUT/panel
    (out/'episodes').mkdir(parents=True,exist_ok=True)
    (out/'tapes').mkdir(exist_ok=True)
    steps=120 if panel=='fair' else 60
    seeds=list(SEEDS[panel])
    proto=dict(panel=panel,seeds=seeds,arms=ARMS[panel],fleets=[6,12,18],delays=[2,4,6],steps=steps,
               configurations={a:asdict(config(a)) for a in ARMS[panel]},script=sha256(Path(__file__).read_bytes()).hexdigest(),
               endpoint_family='fair: three paired contrasts x throughput, unsafe-step percentage, contact count; 20000 seed-cluster bootstrap draws; Bonferroni nine',
               plant_caps=json.loads((OUT/'plant_caps.json').read_text()) if panel=='test' else None)
    raw=json.dumps(proto,indent=2,sort_keys=True).encode()
    protocol=out/'protocol.json'
    if protocol.exists():assert protocol.read_bytes()==raw
    else:protocol.write_bytes(raw)
    for s,n in product(seeds,proto['fleets']):
        tape=out/'tapes'/f'n{n}_s{s}.json'
        if not tape.exists():sim.write_tape(tape,sim.build_tape(s,sim.config_for(s,n,steps)))
    jobs=[(panel,s,n,d,a,steps,sha256(raw).hexdigest()) for s,n,d,a in product(seeds,proto['fleets'],proto['delays'],ARMS[panel])]
    with ProcessPoolExecutor(12) as pool:
        for _ in pool.map(execute,jobs):pass

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('panels',nargs='+',choices=SEEDS)
    for panel in parser.parse_args().panels: main(panel)
