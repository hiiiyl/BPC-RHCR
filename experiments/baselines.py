"""Extend the released main panels on their original tapes. Run with Python 3.10."""
import csv
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

OUT = Path(__file__).resolve().parents[1]
RELEASE = OUT
ADAPTER = RELEASE / "experiments/external_adapter"
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "jit-cache")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["RCSR_REPO_ROOT"] = str(RELEASE / "upstream")
sys.dont_write_bytecode = True
sys.path.insert(0,str(ADAPTER))
import run_external as ext
from run_spatial import DelayedPIBT

METHODS = ("RHCR-adapted","CC-RHCR","BaF-guided","PIBT-adapted")

def run(job):
    panel,seed,fleet,delay,h,arm,tape_hash=job
    folder=OUT/"raw"/panel
    path=folder/f"n{fleet}_d{delay}_s{seed}_{arm}.json.gz"
    if path.exists():
        with gzip.open(path,"rt") as f: saved=json.load(f)
        assert (saved["seed"],saved["fleet"],saved["delay"],saved["arm"],saved["steps"],saved["tape_sha256"])==(seed,fleet,delay,arm,h,tape_hash)
        assert len(saved["commands"])==len(saved["unsafe_flags"])==h
        return
    tape=RELEASE/"raw"/panel/"tapes"/f"n{fleet}_s{seed}.json"
    if not tape.exists():
        tape.parent.mkdir(exist_ok=True,parents=True)
        ext.bpc.write_tape(tape,ext.bpc.build_tape(seed,ext.bpc.config_for(seed,fleet,h)))
    flags=[]
    execute=ext.bpc.SweptPhysicalReplay.execute
    def observe(plant,step,positions,holds):
        v=execute(plant,step,positions,holds)
        assert step==len(flags)
        flags.append(bool(v["unsafe"]))
        return v
    with ExitStack() as stack:
        stack.enter_context(patch.object(ext.bpc.SweptPhysicalReplay,"execute",observe))
        if arm=="PIBT-adapted":
            stack.enter_context(patch.object(ext.native,"RHCRAdapted",DelayedPIBT))
        record=ext.native_episode(seed,fleet,delay,"RHCR-adapted" if arm=="PIBT-adapted" else arm,h,tape,record_commands=True)
    assert record["tape_sha256"]==tape_hash and len(flags)==len(record["commands"])==h
    record.update(arm=arm,unsafe_flags=flags)
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt",compresslevel=3,encoding="utf8") as f:
        json.dump(record,f,default=ext.bpc._json_scalar,separators=(",",":"),allow_nan=False)
    tmp.replace(path)

if __name__=="__main__":
    with (RELEASE/"results/main/episodes.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["panel"] in ("main-short","main-long") and r["arm"]=="RCSR"]
    jobs=[(r["panel"],int(r["seed"]),int(r["fleet"]),int(r["delay"]),int(r["steps"]),arm,r["tape"]) for r in rows for arm in METHODS]
    assert len(set(jobs))==len(jobs)==4320
    for panel in ("main-short","main-long"):(OUT/"raw"/panel).mkdir(parents=True,exist_ok=True)
    if "--probe" in sys.argv:
        run(next(j for j in jobs if j[0]=="main-short" and j[1:4]==(111000,6,2) and j[5]=="PIBT-adapted"))
    else:
        with ProcessPoolExecutor(max_workers=12) as pool:
            futures={pool.submit(run,j):j for j in jobs}
            for i,f in enumerate(as_completed(futures),1):
                try:f.result()
                except Exception:
                    print("FAILED",futures[f],flush=True)
                    for pending in futures:pending.cancel()
                    raise
                if i%25==0 or i==len(jobs):print(i,"/",len(jobs),flush=True)
