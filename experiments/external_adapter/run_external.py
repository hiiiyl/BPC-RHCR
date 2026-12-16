"""Paired external comparison against the accepted RCSR fixed-delay methods."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
BPC = ROOT.parent / "external"
UPSTREAM = Path(os.environ.get("RCSR_REPO_ROOT", ROOT.parents[1] / "upstream"))
BPC_REVISION = "bf7562ca0e1535546cf012a63aa280ec77ea7680"
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["RCSR_REPO_ROOT"] = str(UPSTREAM)
sys.path[:0] = [str(BPC / "scripts")]

import upgrade_experiment as bpc
from bootstrap_upgrade import activate_upstream
import numpy as np
from urban_lifelong_planning import revision_experiment as native


# Match experiments/main_runner.py in the pinned upstream revision.
NATIVE = {
    "RCSR": ("RCSR-Component-Task-History", "support_separated_forward_v1"),
    "RHCR-adapted": ("RHCR-adapted", "nominal"),
    "CC-RHCR": ("CC-RHCR", "nominal"),
    "BaF-guided": ("BaF-guided RHCR", "nominal"),
    "EMC-RHCR": ("EMC-RHCR", "nominal"),
    "Deterministic-replay": ("Deterministic replay", "nominal"),
    "Index-only-EP": ("Index-only EP", "nominal"),
    "Spatial-replay-no-graph": ("Spatial replay no graph", "nominal"),
}
SHORT = ("SP-Gated", *NATIVE)
LONG = ("SP-Gated", "RCSR", "RHCR-adapted", "CC-RHCR", "BaF-guided")
FLEETS, DELAYS = (6, 12, 18), (2, 4, 6)
COUNTS = ("physical_pair_contacts", "physical_pair_near_misses", "physical_building_contacts",
          "physical_boundary_contacts")
FROZEN = ROOT.parents[1] / "data/protocols/external-short/protocol.json"


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=bpc._json_scalar,
                      allow_nan=False).encode("utf-8")


def digest(data):
    return sha256(data).hexdigest()


def write_atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def setup(bpc_protocol):
    config, service = bpc.DynamicsAwareConfig(), bpc.ServicePrefixConfig(min_residual_gain=.125, late_recovery=True)
    canonical = lambda v: json.loads(json_bytes(asdict(v)))
    if (canonical(config) != bpc_protocol["controller_config"]
            or canonical(service) != bpc_protocol["service_prefix_config"]):
        raise ValueError("controller configuration differs from the frozen SP-Gated panel")
    return config, service


def verify_sources(bpc_protocol):
    upstream_path, _ = activate_upstream()
    for root, key in ((BPC, "source_sha256"), (upstream_path, "upstream_source_sha256")):
        for file, expected in bpc_protocol[key].items():
            if digest((root / file).read_bytes()) != expected:
                raise ValueError(f"frozen source mismatch at {root / file}")


def native_episode(seed, fleet, delay, arm, steps, path, *, record_commands=False):
    captured = []

    class ReadOnlyObserver(bpc.ObservedTapeEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.prefilter = []
            captured.append(self)

        def _resolve_moves(self, proposals):
            result = super()._resolve_moves(proposals)
            self.prefilter.append(bool(self.last_pre_filter))
            return result

    method, reference = NATIVE[arm]
    spec = native.EpisodeSpec(experiment="integrated_development_proposal", method=method, seed=seed,
                              fleet=fleet, delay=delay, steps=steps, goal_release=True,
                              reference_policy=reference)
    with patch.object(native, "FormalTapeCityEnv", ReadOnlyObserver):
        summary, tasks, records = native.run_episode(spec, path)
    env, = captured
    # Replay after the closed loop. The evaluator cannot change the upstream
    # decisions, execution, task service, feedback, or measured planning cost.
    tape, _ = bpc.load_tape(path)
    env.positions = [tuple(point) for point in tape["initial_state"]["uav_positions"]]
    physical = bpc.SweptPhysicalReplay(env)
    commands, cycles = [], []
    for record in records:
        start = record["step"]
        attained = record["attained_state_messages"]
        holds = record["issued_holds"]
        step_actual = []
        for offset, reports in enumerate(attained):
            step = start + offset
            endpoints = tuple(tuple(message["position"]) for message in reports)
            if any(message["timestamp"] != step + 1 for message in reports):
                raise ValueError(f"native step ledger mismatch at {step}")
            step_actual.append(physical.execute(step, endpoints, holds[offset]))
            if record_commands:
                commands.append({"step": step, "references": record["issued_references"][offset],
                                 "holds": holds[offset], "indices": record["issued_path_indices"][offset],
                                 "before": physical.snapshots[-2].grid_positions, "after": endpoints})
        continuous = {h: {kind: int(any(row[kind] for row in step_actual[:h]))
                           for kind in ("contact", "close", "obstacle", "boundary", "unsafe")}
                      for h in range(1, len(attained) + 1)}
        outcomes = {h: int(any(env.prefilter[start:start + h])) for h in range(1, len(attained) + 1)}
        cycles.append({"step": start, "issued": len(attained), "planning_ms": record["total_cycle_time_ms"],
                       "start_error": record["mean_planning_start_error"],
                       "continuous_outcome": continuous, "outcome": outcomes, "risk": {},
                       "continuous_risk": {}, "planning_failure": record["planning_failure"],
                       "nominal_fallback": record["planner_wait_fallback"]})
    if sum(cycle["issued"] for cycle in cycles) != steps or len(env.prefilter) != steps:
        raise ValueError("native evaluation omitted an execution step")
    output = {
        "arm": arm, "seed": seed, "fleet": fleet, "delay": delay, "steps": steps,
        "tape_sha256": tape["metadata"]["payload_sha256"], "throughput": summary["throughput"],
        "steady_state_throughput": summary["steady_state_throughput"],
        "responses": [row["observed_duration"] for row in tasks if row["event_observed"]],
        "p90_response_time": summary["p90_response_time"],
        "safety_interventions": summary["safety_intervention_count"], "grid_collisions": summary["collision_count"],
        "initial_cohort_completion_fraction": summary["initial_cohort_completion_fraction"],
        "initial_cohort_restricted_wait": summary["initial_cohort_restricted_wait_steps"],
        "cycles": cycles, "physical_event_trace": physical.event_trace,
        **{event: physical.events[event] for event in COUNTS},
        "native_effective_reference": summary["effective_reference_controller"],
        "native_estimator": summary["estimator_implementation"],
        "oracle_graph_violations": summary["invalid_graph_transition_count"],
        "native_guide_routes": summary.get("route_generated_count"),
        "native_fallback_routes": summary.get("route_fallback_count"),
    }
    if record_commands:
        output["commands"] = commands
    return output
