"""Check published panel summaries using only the archived per-episode outputs."""
import csv
from collections import defaultdict
from statistics import mean
from pathlib import Path
import sys

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/"experiments/release"))
from analyse import stats

def read(name):
    with (base/"results"/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def check(x,y):
    if abs(float(x)-float(y))>1e-9:
        raise ValueError((x,y))

groups=defaultdict(list)
cases=defaultdict(set)
for r in read("main/episodes"):
    groups[r["panel"],r["arm"]].append(r)
    cases[tuple(r[k] for k in ("panel","seed","fleet","delay","tape"))].add(r["arm"])
assert len(cases)==1080 and all(len(v)==6 for v in cases.values())
assert len(groups)==12
for row in read("main/means"):
    rows=groups[row["panel"],row["arm"]]
    check(len(rows),row["episodes"])
    for k in ("throughput","unsafe_percent","contacts","near","buildings","boundary"):
        check(mean(float(r[k]) for r in rows),row[k])
print("Main comparison: 6480 episodes, 1080 paired conditions")
for panel in ("fair","matched","ablation","mismatch"):
    rows=read(panel+"/original_episodes")+read(panel+"/additional_episodes")
    data=defaultdict(list)
    tapes=defaultdict(set)
    for r in rows:
        data[r["arm"]].append(r)
        tapes[r["seed"],r["fleet"],r["delay"]].add(r["tape_sha256"])
    assert all(len(t)==1 for t in tapes.values())
    assert all(len(v)==len(tapes) for v in data.values())
    for row in read(panel+"/estimates"):
        if row["batch"]!="combined":continue
        k=row["metric"]
        if k not in ("throughput","contacts","exposure","postwarmup","near","buildings"):continue
        values={a:mean(float(r[k]) for r in v) for a,v in data.items()}
        name=row["contrast"]
        if name in values:check(values[name],row["mean"])
        for a in values:
            for b in values:
                if name==a+"-"+b:check(values[a]-values[b],row["mean"])
    print(panel,len(rows),"episodes")
rows=read("release/episodes")
for r in rows:
    for k in ("seed","n","d"):r[k]=int(r[k])
expected=read("release/effects")
for mode in ("grid","body","sensitivity","matched"):
    ref=[r for r in expected if r["panel"]==mode]
    pairs=list(dict.fromkeys((r["left"],r["right"]) for r in ref))
    actual=stats(rows,mode,pairs)
    assert len(actual)==len(ref)>0
    for x,y in zip(actual,ref):
        for k in ("metric","left","right"):assert x[k]==y[k]
        for k in ("mean_left","mean_right","delta","low","high"):check(x[k],y[k])
    print(mode,len(ref),"paired estimates and bootstrap intervals verified")
