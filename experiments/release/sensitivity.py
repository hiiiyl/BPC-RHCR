from panel import *
from functools import partial
variants={'Base':{},'Gain05':dict(min_service_gain=.05),'Five':dict(max_candidates=5),'Residual25':dict(min_residual_gain=.25),'Win625':dict(min_win_fraction=.625),'Savings2':dict(min_savings=2.),'Draw32':dict(samples=32),'Risk025':dict(continuous_budget=.025),'Risk10':dict(continuous_budget=.1)}
def test(job):
    s,a=job
    t=HERE/'tapes'/f'n12_s{s}.json'
    dest=HERE/'sensitivity'/f'{s}_{a}.json.gz'
    if dest.exists():return
    opts=variants[a]
    cfg=sim.ServicePrefixConfig(late_recovery=True,min_residual_gain=.125)
    with ExitStack() as st:
        if a in ('Win625','Savings2','Draw32'):st.enter_context(patch.object(sim,'PairedServiceAllocator',partial(sim.PairedServiceAllocator,**opts)))
        else:cfg=replace(cfg,**opts)
        r=sim.run_episode(s,12,4,'SP-Gated',240,t,quality=True,record_commands=True,service_config=cfg)
    assert r['tape_sha256']==sim.load_tape(t)[0]['metadata']['payload_sha256'] and len(r['commands'])==240
    r.update(variant=a,edits=opts)
    quality.save_episode(dest,r)
if __name__=='__main__':
    quality.activate_upstream()
    (HERE/'sensitivity').mkdir(exist_ok=True)
    jobs=list(product(range(313000,313012),variants))
    (HERE/'sensitivity.json').write_text(json.dumps(dict(variants=variants,jobs=jobs,fleet=12,delay=4,steps=240),indent=1))
    for s,a in jobs:
        t=HERE/'tapes'/f'n12_s{s}.json'
        if not t.exists():sim.write_tape(t,sim.build_tape(s,sim.config_for(s,12,240)))
    with ProcessPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(test,jobs)):print(i+1,flush=True)
