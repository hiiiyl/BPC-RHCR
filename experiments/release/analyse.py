from historical import *
def row(x):
    assert len(x['commands'])==x['steps']==sum(y['issued'] for y in x['cycles'])
    assert len(x['responses'])==sum(len(y['completed_agents']) for y in x['commands'])==round(x['throughput']*x['steps'])
    t=[-1]*x['fleet'];gap=0
    for y in x['commands']:
        for j in y['completed_agents']:
            gap=max(gap,y['step']-1-t[j]);t[j]=y['step']
    gap=max(gap,x['steps']-1-min(t))
    return dict(seed=x['seed'],n=x['fleet'],d=x['delay'],tape=x['tape_sha256'],throughput=x['throughput'],exposure=100*sum(y['unsafe'] for y in x['commands'])/x['steps'],contacts=x['physical_pair_contacts'],gap=gap,cpu=sum(y['planning_cpu_ms'] for y in x['cycles'])/x['steps'])
def stats(rows,mode,pairs):
    table=defaultdict(dict)
    for r in rows:
        if r['mode']!=mode:continue
        k=r['seed'],r['n'],r['d']
        assert k not in table[r['arm']]
        table[r['arm']][k]=r
    ref=next(iter(table.values()));keys=sorted(ref)
    N=60 if mode=='matched' else 12
    assert len(keys)==(540 if mode=='matched' else 12) and len(set(k[0] for k in keys))==N
    ix=np.random.default_rng(312099).integers(N,size=(20000,N))
    output=[]
    for a,v in table.items():
        assert set(v)==set(keys) and all(v[k]['tape']==ref[k]['tape'] for k in keys)
    for metric in (['throughput','exposure','contacts'] if mode=='matched' else ['throughput','exposure','contacts','gap','cpu']):
        z={a:np.array([float(v[k][metric]) for k in keys]).reshape(N,-1).mean(axis=1) for a,v in table.items()}
        for a,b in pairs:
            dif=z[a]-z[b];dif[np.abs(dif)<1e-12]=0;lo,hi=np.quantile(dif[ix].mean(axis=1),[.025,.975])
            output.append(dict(panel=mode,metric=metric,left=a,right=b,mean_left=z[a].mean(),mean_right=z[b].mean(),delta=dif.mean(),low=lo,high=hi,positive_differences=int(sum(dif>0))))
    return output
def main():
    rows=[];effects=[]
    for mode in ('grid','body','sensitivity','matched'):
        paths=sorted((P/'sensitivity').glob('*.gz') if mode=='sensitivity' else (P/'raw').glob(mode+'_*.gz'))
        size=dict(grid=60,body=36,sensitivity=108,matched=540)[mode]
        assert len(paths)==size,(mode,len(paths))
        for path in paths:
            x=load(path)
            rows.append(dict(mode=mode,arm=x.get('label',x.get('variant')),**row(x)))
        pairs=[('Gate','Guard'),('Gate','Direct')]
        if mode=='grid':pairs.extend([('Region','Stock'),('Direct','Region'),('Gate','Stock')])
        if mode=='sensitivity':pairs=[(a,'Base') for a in json.loads((P/'sensitivity.json').read_text())['variants'] if a!='Base']
        if mode=='matched':
            root=P/'inputs' if (P/'inputs').exists() else B/'results/matched'
            for x in read(root/'original_episodes.csv')+read(root/'additional_episodes.csv'):
                if x['arm'] in ['B','C']:
                    rows.append(dict(mode=mode,arm={'B':'Guard','C':'Gate'}[x['arm']],seed=int(x['seed']),n=int(x['fleet']),d=int(x['delay']),tape=x['tape_sha256'],throughput=x['throughput'],exposure=x['exposure'],contacts=x['contacts'],gap='',cpu=''))
        effects+=stats(rows,mode,pairs)
    if rows:save('episodes',rows);save('effects',effects)
if __name__=='__main__':main()


