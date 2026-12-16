"""Execute the frozen BPC service-prefix policy and single-mechanism ablations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import platform

for _setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_setting] = "1"

from upgrade_experiment import (
    ROOT, DynamicsAwareConfig, ServicePrefixConfig, _json_scalar, activate_upstream,
    build_tape, config_for, load_tape, run_episode, warm_kernels, write_tape,
)
from upgrade_baselines import RCSR_REVISION


FROZEN_BPC = "bf7562ca0e1535546cf012a63aa280ec77ea7680"
FULL_ARM = "SP-Gated"
ARMS = {
    FULL_ARM: (FULL_ARM, {}, "Frozen service-prefix policy with paired allocator, time-weighted first service, residual scoring, retain-first repair, and hard continuous-unsafe threshold."),
    "SP-NoPairedAllocator": ("SP", {}, "Use the stock RCSR task allocator; keep the full service-prefix controller."),
    "SP-NoResidual": (FULL_ARM, {"use_residual_scoring": False}, "Disable residual acceptance and residual headroom; keep completion nondecrease, time weighting and the remaining gates."),
    "SP-NoLateRepair": (FULL_ARM, {"late_recovery": False}, "Disable the retain-first, alter-second candidate family; keep other proposals and the horizon-shortening fallback."),
    "SP-NoServiceTime": (FULL_ARM, {"prioritize_service_time": False}, "Replace time-weighted service gain/headroom with end-of-prefix completions; keep completion nondecrease, residual, risk tests and allocator."),
    "SP-NoPhysicalThreshold": (FULL_ARM, {"continuous_budget": 1.}, "Remove only the hard continuous-unsafe threshold; keep the grid threshold, physical-risk forecasts, dominance comparisons and actual execution filter."),
}


def write_json(path, data, *, compact=False):
    if compact:
        content = json.dumps(data, separators=(",", ":"), default=_json_scalar, allow_nan=False)
    else:
        content = json.dumps(data, indent=2, default=_json_scalar, allow_nan=False) + "\n"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def orders(params):
    seed, fleet, delay = params
    arms = tuple(ARMS)
    offset = (seed + fleet + delay) % len(arms)
    return arms[offset:] + arms[:offset]


def run_condition(case, directory, steps, config, protocol_sha256):
    seed, fleet, delay = case
    tape = directory / "tapes" / f"n{fleet}_s{seed}.json"
    payload = load_tape(tape)[0]["metadata"]["payload_sha256"]
    for pos, arm in enumerate(orders(case)):
        path = directory / "episodes" / f"n{fleet}_d{delay}_s{seed}_{arm}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if (data["seed"], data["fleet"], data["delay"], data["steps"], data["arm"],
                data["tape_sha256"], data["protocol_sha256"], data["ablation_order_position"]) != (
                    seed, fleet, delay, steps, arm, payload, protocol_sha256, pos):
                raise ValueError(f"saved episode differs from the protocol: {path}")
            continue
        runtime_arm, edits, _ = ARMS[arm]
        policy = replace(config, **edits)
        data = run_episode(seed, fleet, delay, runtime_arm, steps, tape, samples=config.samples,
                           record_commands=True, service_config=policy)
        data.update(arm=arm, runtime_arm=runtime_arm, protocol_sha256=protocol_sha256,
                    ablation_order_position=pos, ablation_config_overrides=edits)
        write_json(path, data, compact=True)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(76200, 76230)))
    parser.add_argument("--fleets", nargs="+", type=int, default=[6, 12, 18])
    parser.add_argument("--delays", nargs="+", type=int, default=[2, 4, 6])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--reference-tapes", type=Path, help="compare to any matching archived reference tape")
    args = parser.parse_args()
    if args.steps < 1 or args.workers < 1 or any(
        len(values) != len(set(values)) for values in (args.seeds, args.fleets, args.delays)
    ):
        parser.error("positive steps/workers and unique scenario dimensions are required")
    upstream, manifest = activate_upstream()
    cfg = ServicePrefixConfig(min_residual_gain=.125, late_recovery=True)
    controlled = DynamicsAwareConfig()
    sources = [*sorted((ROOT / "src" / "bpc_rhcr").rglob("*.py")),
               *sorted((ROOT / "scripts").glob("*.py")), ROOT / "config" / "upstream-rcsr.json"]
    protocol = {
        "version": "service-prefix-manuscript-ablation-v1", "parent_bpc_revision": FROZEN_BPC,
        "upstream_revision": RCSR_REVISION, "seeds": args.seeds, "fleets": args.fleets, "delays": args.delays,
        "steps": args.steps, "samples": cfg.samples, "arms": list(ARMS), "budget": .05,
        "ablation_reference": FULL_ARM, "baseline_arm": FULL_ARM,
        "arm_definitions": {arm: values[2] for arm, values in ARMS.items()},
        "ablation_runtime_arms": {arm: values[0] for arm, values in ARMS.items()},
        "ablation_config_overrides": {arm: values[1] for arm, values in ARMS.items()},
        "service_prefix_config": asdict(cfg), "controller_config": asdict(controlled),
        "arm_discrete_budgets": {arm: cfg.discrete_budget for arm in ARMS},
        "arm_continuous_budgets": {arm: values[1].get("continuous_budget", cfg.continuous_budget) for arm, values in ARMS.items()},
        "record_commands": True, "shadow_service": False, "workers": args.workers,
        "run_order": "(seed + fleet + delay) modulo arm count; rotate declared arm order",
        "python": platform.python_version(), "packages": {key: version(key) for key in ("numpy", "scipy", "numba")},
        "upstream_source_verified": True,
        "evaluation": "RCSR grid execution and task service; swept PD replay of accepted endpoints; delayed replay telemetry for forecasting",
        "source_sha256": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in sources},
        "upstream_source_sha256": {path: sha256((upstream / path).read_bytes()).hexdigest() for path in manifest["git_blob_sha1"]},
    }
    output = args.output.resolve()
    (output / "episodes").mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            parser.error("saved protocol differs; select a fresh output for changed source or configuration")
    else:
        write_json(protocol_path, protocol)
    protocol_hash = sha256(protocol_path.read_bytes()).hexdigest()
    for seed, fleet in product(args.seeds, args.fleets):
        name = f"n{fleet}_s{seed}.json"
        tape = output / "tapes" / name
        if not tape.exists():
            write_tape(tape, build_tape(seed, config_for(seed, fleet, args.steps)))
        metadata = load_tape(tape)[0]["metadata"]
        if (metadata["seed"], metadata["uav_count"], metadata["episode_steps"]) != (seed, fleet, args.steps):
            raise ValueError(f"invalid tape configuration: {tape}")
        if args.reference_tapes is not None:
            reference = args.reference_tapes / name
            if reference.exists() and load_tape(reference)[0]["metadata"]["payload_sha256"] != metadata["payload_sha256"]:
                raise ValueError(f"tape disagreement with reference experiment: {tape}")
    cases = list(product(args.seeds, args.fleets, args.delays))
    if args.workers == 1:
        warm_kernels()
        for index, case in enumerate(cases, 1):
            print(index, len(cases), run_condition(case, output, args.steps, cfg, protocol_hash), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_condition, case, output, args.steps, cfg, protocol_hash) for case in cases]
            for index, future in enumerate(as_completed(futures), 1):
                print(index, len(cases), future.result(), flush=True)


if __name__ == "__main__":
    main()
