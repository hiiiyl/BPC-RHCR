from panel import *
if __name__=='__main__':
    quality.activate_upstream()
    jobs=list(product([*range(143012,143030),*range(204000,204030)],(18,12,6),(2,4,6),['matched'],['Direct']))
    (HERE/'extension.json').write_text(json.dumps(dict(jobs=jobs,reason='Complete the historical 60-cluster matched panel after the first 12',steps=240),indent=1))
    for s,n,d,m,a in jobs:
        t=HERE/'tapes'/f'n{n}_s{s}.json'
        if not t.exists():sim.write_tape(t,sim.build_tape(s,sim.config_for(s,n,240)))
    with ProcessPoolExecutor(15) as pool:
        for i,x in enumerate(pool.map(run,jobs)):print(i+1,x,flush=True)
