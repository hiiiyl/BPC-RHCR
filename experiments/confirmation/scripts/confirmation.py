"""Run the fixed submission-readiness panels in independent directories."""
from final_panel import sim,BASE,Confidence,ExitStack,patch,save_episode,read_episode
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from hashlib import sha256
from pathlib import Path
import json
ROOT=sim.ROOT
OUT=ROOT/'results/confirmation'
PANELS={'recovery':(range(141000,141012),1000,['SP-Gated','Selective']),
        'mismatch':(range(142000,142016),60,['Nominal','Mild','Middle','Lower']),
        'matched':(range(143000,143030),240,['A','B','C','AllocGuard','PrefixStock'])}
caps=json.loads((ROOT/'results/final-revision/plant_caps.json').read_bytes())
CAPS={'Nominal':1.8,'Mild':caps['Mild'],'Lower':caps['Moderate'],'Middle':(caps['Mild']+caps['Moderate'])/2}
def run(job):
    panel,s,n,d,a,steps,digest=job
    path=OUT/panel/'episodes'/f'n{n}_d{d}_s{s}_{a}.json.gz'
    tape=OUT/panel/'tapes'/f'n{n}_s{s}.json'
    tape_hash=sim.load_tape(tape)[0]['metadata']['payload_sha256']
    key=s,n,d,a
    if path.exists():
        read_episode(path,key,steps,digest,tape_hash);return
    runtime={'A':'RCSR','B':'SP-Guard','C':'SP-Gated','PrefixStock':'SP','AllocGuard':'SP-Guard','Selective':'Selective'}.get(a,'SP-Gated')
    cfg=BASE;plant=sim.DynamicsAwareConfig()
    with ExitStack() as stack:
        if a=='AllocGuard':stack.enter_context(patch.object(sim,'PAIRED_ARMS',sim.PAIRED_ARMS|{runtime}))
        if panel=='mismatch':
            cfg=replace(BASE,dynamics_samples=128,verify_samples=256)
            plant=replace(plant,dynamics=replace(plant.dynamics,v_max=CAPS[a]))
            stack.enter_context(patch.object(sim,'ServicePrefixController',Confidence))
        r=sim.run_episode(s,n,d,runtime,steps,tape,quality=True,record_commands=True,service_config=cfg,controller_config=plant)
    r.update(arm=a,runtime=runtime,protocol_sha256=digest)
    save_episode(path,r)
def main():
    for panel,(seeds,steps,arms) in PANELS.items():
        folder=OUT/panel
        for sub in ('episodes','tapes'):(folder/sub).mkdir(exist_ok=True,parents=True)
        proto=dict(seeds=list(seeds),steps=steps,arms=arms,caps=CAPS if panel=='mismatch' else None,
          frozen=sha256((ROOT/'audit/confirmation_protocol.md').read_bytes()).hexdigest(),runner=sha256(Path(__file__).read_bytes()).hexdigest())
        raw=json.dumps(proto,sort_keys=True).encode();p=folder/'protocol.json'
        if p.exists():assert p.read_bytes()==raw
        else:p.write_bytes(raw)
        for s,n in product(seeds,(6,12,18)):
            t=folder/'tapes'/f'n{n}_s{s}.json'
            if not t.exists():sim.write_tape(t,sim.build_tape(s,sim.config_for(s,n,steps)))
        jobs=[(panel,s,n,d,a,steps,sha256(raw).hexdigest()) for s,n,d,a in product(seeds,(6,12,18),(2,4,6),arms)]
        with ProcessPoolExecutor(14) as pool:
            for _ in pool.map(run,jobs):pass
if __name__=='__main__':main()
