"""Replay a row of a paper panel and verify it against its recorded outcomes."""
import argparse, csv, gzip, json, os, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace

root = Path(__file__).resolve().parent
os.environ["RCSR_REPO_ROOT"] = str(root/"upstream")
harness = {"main-short":"main", "main-long":"main", "matched":"confirmation",
           "fair":"matched120", "mismatch":"confirmation", "ablation":"ablation"}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("panel",choices=harness)
parser.add_argument("index",type=int,nargs="?",default=0,help="zero-based row in the panel")
args=parser.parse_args()
panel=args.panel
main=panel.startswith("main-")
paths=[root/"results/main/episodes.csv"] if main else sorted((root/"results"/panel).glob("*_episodes.csv"),reverse=True)
rows=[]
for path in paths:
    with path.open() as f:
        rows.extend(r for r in csv.DictReader(f) if r.get("panel",panel)==panel)
r=rows[args.index]
s,n,d,h=[int(r[k]) for k in ("seed","fleet","delay","steps")]
a=r["arm"]
digest=r.get("protocol_sha256","paper")
expected=r.get("tape",r.get("tape_sha256"))
print(panel,args.index,a,s,n,d,h)
if main and a not in ("SP-Gated","RCSR"):
    from experiments import baselines
    folder=root/"raw"/panel
    folder.mkdir(exist_ok=True,parents=True)
    baselines.run((panel,s,n,d,h,a,expected))
    path=folder/f"n{n}_d{d}_s{s}_{a}.json.gz"
    value=json.loads(gzip.decompress(path.read_bytes()))
else:
    sys.path.insert(0,str(root/"experiments"/harness[panel]/"scripts"))
    import upgrade_experiment as sim
    sim.activate_upstream()
    with TemporaryDirectory() as temp:
        folder=Path(temp)/panel
        for sub in ("episodes","tapes"):
            (folder/sub).mkdir(parents=True)
        tape=folder/"tapes"/f"n{n}_s{s}.json"
        sim.write_tape(tape,sim.build_tape(s,sim.config_for(s,n,h)))
        job=(panel,s,n,d,a,h,digest)
        if main:
            import quality_experiment as run
            run.execute((s,n,d,a),h,folder,digest,expected)
        elif panel=="ablation":
            import manuscript_ablation as run
            runtime,edits,_=run.ARMS[a]
            cfg=replace(run.ServicePrefixConfig(min_residual_gain=.125,late_recovery=True),**edits)
            value=run.run_episode(s,n,d,runtime,h,tape,samples=cfg.samples,record_commands=True,service_config=cfg)
        elif panel=="fair":
            import final_panel as run
            run.OUT=folder.parent
            run.execute(job)
        else:
            import confirmation as run
            run.OUT=folder.parent
            run.run(job)
        if panel!="ablation":
            path,=(folder/"episodes").glob("*.gz")
            value=json.loads(gzip.decompress(path.read_bytes()))
assert value["tape_sha256"]==expected
for metric,key in [("throughput","throughput"),("contacts","physical_pair_contacts"),("near","physical_pair_near_misses")]:
    assert abs(float(r[metric])-value[key])<1e-10,metric
print("Verified tape, throughput, contacts and near misses",value["throughput"])
