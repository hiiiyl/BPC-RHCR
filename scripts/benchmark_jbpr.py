"""Measure JBPR wall time and process peak RSS in fresh Python processes."""
import argparse
import ctypes
from ctypes import wintypes
import json
from time import perf_counter

import numpy as np

from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor


def peak_rss_mib():
    if hasattr(ctypes, "windll"):
        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                ("quota_peak_paged_pool", ctypes.c_size_t), ("quota_paged_pool", ctypes.c_size_t),
                ("quota_peak_nonpaged_pool", ctypes.c_size_t), ("quota_nonpaged_pool", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
            ]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak_working_set / 2**20
    import resource
    import sys

    units = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agents", type=int)
    parser.add_argument("samples", type=int)
    parser.add_argument("horizon", type=int)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    if min(args.agents, args.samples, args.horizon) < 1:
        parser.error("all sizes must be positive")

    spacing = 1 if args.dense else 4
    starts = tuple((i * spacing, 0) for i in range(args.agents))
    alternate = tuple((x, 1) for x, _ in starts)
    paths = tuple(tuple((x, t) for t in range(args.horizon + 1)) for x, _ in starts)
    if args.dense:
        # Column 0 remains stationary. Every other UAV attempts to enter
        # the previous column until all references converge on column 0.
        paths = tuple(tuple((max(0, x - t), 0) for t in range(args.horizon + 1))
                      for x, _ in starts)
    buildings = np.zeros((args.horizon + 2, args.agents * spacing + 1), dtype=bool)
    belief = JointBelief(args.agents, (
        ComponentFactor.from_mapping(range(args.agents), {starts: 0.5, alternate: 0.5}),
    ))
    predictor = JointBeliefPredictor(buildings, samples=args.samples, seed=9173)
    begin = perf_counter()
    result = predictor.predict(belief, paths, horizon=args.horizon)
    elapsed = perf_counter() - begin
    print(json.dumps({
        **vars(args), "seconds": round(elapsed, 3),
        "peak_rss_mib": round(peak_rss_mib(), 2),
        "fleet_risk": result.at(args.horizon).fleet_conflict_probability,
    }))


if __name__ == "__main__":
    main()
