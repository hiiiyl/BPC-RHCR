"""Restartable paired quality panels. One atomic compressed record per episode."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'

from upgrade_experiment import (ROOT,ServicePrefixConfig,UpgradeConfig,activate_upstream,build_tape,
                               config_for,load_tape,run_episode,write_tape,_json_scalar)

def atomic(path,content):
    with NamedTemporaryFile(dir=path.parent,delete=False,suffix='.tmp') as f:
        f.write(content)
        temp=Path(f.name)
    temp.replace(path)


def save_episode(path,data):
    raw=json.dumps(data,default=_json_scalar,separators=(',',':'),allow_nan=False).encode()
    atomic(path,gzip.compress(raw,compresslevel=2,mtime=0))


def read_episode(path,key,steps,protocol,tape):
    with gzip.open(path,'rt',encoding='utf8') as f:
        data=json.load(f)
    if tuple(data[k] for k in ('seed','fleet','delay','arm','steps','protocol_sha256','tape_sha256'))!=(*key,steps,protocol,tape):
        raise ValueError(f'episode provenance mismatch at {path}')
    if [r['step'] for r in data['commands']]!=list(range(steps)) or [t for c in data['cycles'] for t in range(c['step'],c['step']+c['issued'])]!=list(range(steps)):
        raise ValueError(f'incomplete execution at {path}')
    return data


def peak_rss_mib():
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(key,ctypes.c_size_t) for key in (
                'peak','working','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
        data=Counters()
        data.cb=ctypes.sizeof(data)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        handle=ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(data),data.cb):
            raise OSError('GetProcessMemoryInfo failed')
        return data.peak/2**20
    import resource
    scale=2**20 if platform.system()=='Darwin' else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/scale


def execute(key,steps,out,protocol,tape_hash):
    seed,fleet,delay,arm=key
    path=out/'episodes'/f'n{fleet}_d{delay}_s{seed}_{arm}.json.gz'
    if path.exists():
        read_episode(path,key,steps,protocol,tape_hash)
        return 'verified',key
    cfg=ServicePrefixConfig(late_recovery=True,min_residual_gain=.125) if arm=='SP-Gated' else None
    data=run_episode(seed,fleet,delay,arm,steps,out/'tapes'/f'n{fleet}_s{seed}.json',
                     record_commands=True,quality=True,service_config=cfg)
    data.update(protocol_sha256=protocol,worker_peak_rss_mib=peak_rss_mib())
    save_episode(path,data)
    read_episode(path,key,steps,protocol,tape_hash)
    return 'complete',key
