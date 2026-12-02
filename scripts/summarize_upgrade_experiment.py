"""Validate and summarize the paired dynamics upgrade study without changing A5.

All confidence intervals resample seed clusters, keeping each seed's fleet and
delay conditions together. Continuous forecasts exist only for DA; unavailable
baseline calibration is represented as null, never as a zero Brier score.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path

import numpy as np

from summarize_formal_experiment import (
    BINS, METRICS as ORIGINAL_METRICS, episode_metrics as original_episode_metrics,
    grouped_metrics as original_grouped_metrics, mean, pairs,
    read_episodes as original_read_episodes,
)


METRICS = dict(ORIGINAL_METRICS) | {
    "physical_boundary_contacts": "UAV-map-boundary contact onsets per episode",
    "steady_state_throughput": "completed tasks per post-warmup simulator step",
    "initial_cohort_completion_fraction": "fraction of initial task cohort completed by episode end",
    "initial_cohort_restricted_wait": "mean min(completion time, episode end) for initial task cohort",
    "planning_cpu_ms_per_step": "total planning CPU milliseconds divided by simulator steps",
    "planning_wall_ms_per_step": "total planning wall milliseconds divided by simulator steps",
    "model_budget_feasible_rate": "fraction of decisions meeting both evaluated model budgets; absent for baselines",
    "continuous_unsafe_budget_rate": "fraction of continuous forecasts above unsafe budget at selected horizon; DA only",
}
PHYSICAL_EVENTS = ("contact", "close", "obstacle", "boundary", "unsafe")
COUNT_METRICS = ("safety_interventions", "grid_collisions", "physical_pair_contacts",
                 "physical_pair_near_misses", "physical_building_contacts", "physical_boundary_contacts")
for _event in PHYSICAL_EVENTS:
    for _scope in ("first", "issued"):
        METRICS[f"continuous_{_event}_brier_{_scope}"] = f"episode mean {_scope}-prefix {_event} probability squared error; DA only"


def _probability(value):
    return isinstance(value, (int, float)) and isfinite(value) and 0 <= value <= 1


def _verify_files(root, manifest, label):
    if not manifest:
        raise ValueError(f"missing {label} source manifest")
    for relative, expected in manifest.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"invalid {label} source path")
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{label} source hash mismatch: {relative}")


def read_episodes(directory, *, source_root=None, upstream_root=None, require_source_id=True):
    """Check completeness, paired tapes, provenance, execution and forecast units."""
    directory = Path(directory)
    protocol, episodes = original_read_episodes(directory)
    protocol_hash = sha256((directory / "protocol.json").read_bytes()).hexdigest()
    for dimension in ("seeds", "fleets", "delays", "arms"):
        if not protocol[dimension] or len(set(protocol[dimension])) != len(protocol[dimension]):
            raise ValueError("protocol dimensions must be nonempty and unique")
    continuous_budget = protocol.get("controller_config", {}).get("repair", {}).get("continuous_budget", .05)
    discrete_budget = protocol.get("controller_config", {}).get("repair", {}).get("discrete_budget", protocol["budget"])
    if not _probability(continuous_budget) or not _probability(discrete_budget):
        raise ValueError("invalid protocol risk budget")
    if source_root is not None:
        _verify_files(Path(source_root), protocol.get("source_sha256"), "BPC")
    if upstream_root is not None:
        _verify_files(Path(upstream_root), protocol.get("upstream_source_sha256"), "upstream")

    by_key = {(e["seed"], e["fleet"], e["delay"], e["arm"]): e for e in episodes}
    for seed, fleet in product(protocol["seeds"], protocol["fleets"]):
        path = directory / "tapes" / f"n{fleet}_s{seed}.json"
        if not path.is_file():
            raise ValueError(f"missing paired random tape: {path.name}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        metadata = payload["metadata"]
        claimed = metadata.pop("payload_sha256", None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        if sha256(canonical).hexdigest() != claimed:
            raise ValueError(f"tape content hash mismatch: {path.name}")
        if (metadata["seed"], metadata["uav_count"], metadata["episode_steps"]) != (seed, fleet, protocol["steps"]):
            raise ValueError("tape dimensions differ from protocol")
        for delay, arm in product(protocol["delays"], protocol["arms"]):
            if by_key[seed, fleet, delay, arm]["tape_sha256"] != claimed:
                raise ValueError("episode does not use its archived random tape")

    for episode in episodes:
        source_id = episode.get("protocol_sha256")
        if source_id != protocol_hash and (require_source_id or source_id is not None):
            raise ValueError("episode protocol/source fingerprint differs or is missing")
        steps = episode["steps"]
        arm_budget = protocol.get("arm_discrete_budgets", {}).get(episode["arm"], discrete_budget)
        if not _probability(arm_budget):
            raise ValueError("invalid arm-specific discrete budget")
        if not _probability(episode["initial_cohort_completion_fraction"]):
            raise ValueError("invalid initial-cohort completion fraction")
        if not 0 <= episode["initial_cohort_restricted_wait"] <= steps:
            raise ValueError("invalid initial-cohort restricted waiting time")
        throughput = episode["steady_state_throughput"]
        if not isfinite(throughput) or not 0 <= throughput <= len(episode["responses"]) / (steps - min(100, steps // 10)) + 1e-12:
            raise ValueError("invalid steady-state throughput")
        for metric in COUNT_METRICS:
            if not isinstance(episode[metric], int) or episode[metric] < 0:
                raise ValueError("event counts must be nonnegative integers")
        for cycle in episode["cycles"]:
            selected, issued = cycle["selected"], cycle["issued"]
            if not isinstance(selected, int) or not isinstance(issued, int) or not 1 <= issued <= selected:
                raise ValueError("invalid selected/issued prefix lengths")
            if issued != min(selected, steps - cycle["step"]):
                raise ValueError("issued prefix does not match remaining episode length")
            if any(not isfinite(cycle[name]) or cycle[name] < 0 for name in ("planning_cpu_ms", "planning_ms", "start_error")):
                raise ValueError("invalid timing or planning-start error")
            outcomes = cycle["continuous_outcome"]
            if set(map(int, outcomes)) != set(range(1, issued + 1)):
                raise ValueError("continuous outcome does not cover the issued prefix")
            previous = {kind: 0 for kind in PHYSICAL_EVENTS}
            for h in range(1, issued + 1):
                row = outcomes[str(h)]
                if any(row[kind] not in (0, 1) or row[kind] < previous[kind] for kind in PHYSICAL_EVENTS):
                    raise ValueError("continuous outcomes must be binary monotone prefix unions")
                if row["contact"] > row["close"] or row["unsafe"] != int(bool(row["close"] or row["obstacle"] or row["boundary"])):
                    raise ValueError("continuous outcome event unions do not reconcile")
                previous = row
            physical = cycle["continuous_risk"]
            if episode["arm"] in ("DA", "DP", "DG") and not physical:
                raise ValueError("DA episode lacks a continuous forecast")
            if episode["arm"] not in ("DA", "DP", "DG") and physical:
                raise ValueError("unexpected continuous forecast for a baseline/ablation")
            if physical:
                if str(selected) not in physical or str(issued) not in physical:
                    raise ValueError("continuous forecast omits the selected/issued horizon")
                previous = {kind: 0. for kind in PHYSICAL_EVENTS}
                for h in sorted(map(int, physical)):
                    row = physical[str(h)]
                    for kind in PHYSICAL_EVENTS:
                        p = row[f"{kind}_probability"]
                        if not _probability(p) or p + 1e-12 < previous[kind]:
                            raise ValueError("continuous forecasts must be monotone prefix probabilities")
                        previous[kind] = p
                    if row["contact_probability"] > row["close_probability"] + 1e-12:
                        raise ValueError("contact probability exceeds close probability")
                    components = (row["close_probability"], row["obstacle_probability"], row["boundary_probability"])
                    if not max(components) - 1e-12 <= row["unsafe_probability"] <= min(1., sum(components)) + 1e-12:
                        raise ValueError("continuous unsafe union probability is inconsistent")
                expected_anchor = max(0, cycle["step"] - episode["delay"])
                if cycle["telemetry_step"] != expected_anchor:
                    raise ValueError("physical telemetry is not delayed according to protocol")
            feasible = cycle["model_budget_feasible"]
            if episode["arm"] in ("A6", "DA", "DP", "DG"):
                if not isinstance(feasible, bool):
                    raise ValueError("upgraded controller lacks a model feasibility decision")
                unsafe = physical[str(selected)]["unsafe_probability"] if physical else 0.
                expected = cycle["risk"][str(selected)] <= arm_budget + 1e-12 and unsafe <= continuous_budget + 1e-12
                if feasible != expected:
                    raise ValueError("model budget feasibility flag is inconsistent")
            elif feasible is not None:
                raise ValueError("baseline model-budget feasibility must be null")
        if "physical_event_trace" in episode:
            traced = {"physical_pair_contacts": "contacts", "physical_pair_near_misses": "closed_near_misses",
                      "physical_building_contacts": "obstacles", "physical_boundary_contacts": "boundaries"}
            for metric, event in traced.items():
                if sum(len(row[event]) for row in episode["physical_event_trace"]) != episode[metric]:
                    raise ValueError("physical event trace does not reconcile with counts")
    return protocol, episodes


def continuous_pairs(cycles, event, scope):
    for cycle in cycles:
        if cycle["continuous_risk"]:
            h = "1" if scope == "first" else str(cycle["issued"])
            yield cycle["continuous_risk"][h][f"{event}_probability"], cycle["continuous_outcome"][h][event]


def episode_metrics(episode, continuous_budget=.05):
    values = original_episode_metrics(episode)
    cycles = episode["cycles"]
    for name in ("physical_boundary_contacts", "steady_state_throughput",
                 "initial_cohort_completion_fraction", "initial_cohort_restricted_wait"):
        values[name] = episode[name]
    values["planning_cpu_ms_per_step"] = sum(c["planning_cpu_ms"] for c in cycles) / episode["steps"]
    values["planning_wall_ms_per_step"] = sum(c["planning_ms"] for c in cycles) / episode["steps"]
    values["model_budget_feasible_rate"] = mean(c["model_budget_feasible"] for c in cycles)
    values["continuous_unsafe_budget_rate"] = mean(
        c["continuous_risk"][str(c["selected"])]["unsafe_probability"] > continuous_budget
        for c in cycles if c["continuous_risk"])
    for event in PHYSICAL_EVENTS:
        for scope in ("first", "issued"):
            values[f"continuous_{event}_brier_{scope}"] = mean((p - y) ** 2 for p, y in continuous_pairs(cycles, event, scope))
    return values


def calibration(observations, event, scope):
    observations = np.asarray(list(observations), dtype=float).reshape(-1, 2)
    if not len(observations):
        return {"n": 0, "brier": None, "ece": None, "mean_forecast": None, "observed": None}, []
    bounds = np.minimum(np.searchsorted(BINS, observations[:, 0], side="right") - 1, len(BINS) - 2)
    rows, ece = [], 0.
    for i, (left, right) in enumerate(zip(BINS, BINS[1:])):
        selected = observations[bounds == i]
        forecast, observed = map(float, selected.mean(axis=0)) if len(selected) else (None, None)
        rows.append({"event": event, "scope": scope, "lower": float(left), "upper": float(right),
                     "n": len(selected), "mean_forecast": forecast, "event_rate": observed})
        if len(selected):
            ece += len(selected) / len(observations) * abs(forecast - observed)
    return {"n": len(observations), "brier": float(np.mean((observations[:, 0] - observations[:, 1]) ** 2)),
            "ece": float(ece), "mean_forecast": float(observations[:, 0].mean()),
            "observed": float(observations[:, 1].mean())}, rows


def grouped_metrics(episodes, continuous_budget=.05):
    values, _ = original_grouped_metrics(episodes)
    per_episode = [episode_metrics(e, continuous_budget) for e in episodes]
    values.update({name: mean(row[name] for row in per_episode) for name in METRICS})
    cycles = [cycle for episode in episodes for cycle in episode["cycles"]]
    steps = sum(e["steps"] for e in episodes)
    values["simulator_steps"] = steps
    for name in COUNT_METRICS:
        values[name + "_total"] = sum(e[name] for e in episodes)
        values[name + "_per_episode"] = values[name + "_total"] / len(episodes)
    values["planning_cpu_total_ms"] = sum(c["planning_cpu_ms"] for c in cycles)
    values["planning_cpu_ms_per_cycle_pooled"] = values["planning_cpu_total_ms"] / len(cycles)
    values["planning_cpu_ms_per_step_pooled"] = values["planning_cpu_total_ms"] / steps
    physical = [c for c in cycles if c["continuous_risk"]]
    decisions = [c for c in cycles if c["model_budget_feasible"] is not None]
    values["model_budget_decision_cycles"] = len(decisions)
    values["model_budget_feasible_cycles"] = sum(c["model_budget_feasible"] for c in decisions) if decisions else None
    values["model_budget_feasible_rate_pooled"] = mean(c["model_budget_feasible"] for c in decisions)
    values["continuous_forecast_cycles"] = len(physical)
    over_budget = sum(c["continuous_risk"][str(c["selected"])]["unsafe_probability"] > continuous_budget for c in physical)
    values["continuous_unsafe_budget_cycles"] = over_budget if physical else None
    values["continuous_unsafe_budget_rate_pooled"] = over_budget / len(physical) if physical else None
    values["selected_horizon_mean_pooled"] = mean(c["selected"] for c in cycles)
    values["issued_horizon_mean_pooled"] = steps / len(cycles)
    bins = []
    for scope in ("first", "issued"):
        _, rows = calibration((pair for e in episodes for pair in pairs(e["cycles"], scope)), "prefilter_conflict", scope)
        bins.extend(rows)
        for event in PHYSICAL_EVENTS:
            pooled, rows = calibration((pair for e in episodes for pair in continuous_pairs(e["cycles"], event, scope)), event, scope)
            values.update({f"continuous_{event}_{name}_{scope}_pooled": value for name, value in pooled.items()})
            bins.extend(rows)
    return values, bins


def paired_contrasts(episodes, reference, fleet, delay, rng, *, resamples=5000, continuous_budget=.05, target="DA"):
    """Selected arm minus reference; one bootstrap draw is a complete seed cluster."""
    by_arm = {arm: {} for arm in (target, reference)}
    for episode in episodes:
        if episode["arm"] in by_arm:
            key = episode["seed"], episode["fleet"], episode["delay"]
            by_arm[episode["arm"]][key] = episode_metrics(episode, continuous_budget)
    if by_arm[target].keys() != by_arm[reference].keys():
        raise ValueError("paired comparison has missing episode keys")
    output = []
    for metric in METRICS:
        by_seed = defaultdict(list)
        for key, metrics in by_arm[target].items():
            value, base = metrics[metric], by_arm[reference][key][metric]
            if value is not None and base is not None:
                by_seed[key[0]].append(value - base)
        if not by_seed:
            continue  # No fabricated DA-vs-baseline continuous calibration comparison.
        differences = np.array([np.mean(by_seed[seed]) for seed in sorted(by_seed)])
        low, high = None, None
        if len(differences) > 1:
            indices = rng.integers(0, len(differences), size=(resamples, len(differences)))
            low, high = map(float, np.quantile(differences[indices].mean(axis=1), (.025, .975)))
        output.append({"fleet": fleet, "delay": delay, "arm": target, "reference": reference,
                       "metric": metric, "paired_seeds": len(differences),
                       "paired_episodes": sum(map(len, by_seed.values())),
                       "delta": float(differences.mean()), "ci_lower": low, "ci_upper": high,
                       "bootstrap_resamples": resamples, "cluster": "seed"})
    return output


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(directory, *, source_root=None, upstream_root=None, require_source_id=True, resamples=5000):
    directory = Path(directory)
    protocol, episodes = read_episodes(directory, source_root=source_root, upstream_root=upstream_root,
                                        require_source_id=require_source_id)
    budget = protocol.get("controller_config", {}).get("repair", {}).get("continuous_budget", .05)
    groups, conditions = defaultdict(list), defaultdict(list)
    for episode in episodes:
        fleet, delay, arm = episode["fleet"], episode["delay"], episode["arm"]
        groups[fleet, delay, arm].append(episode)
        groups["all", "all", arm].append(episode)
        conditions[fleet, delay].append(episode)
    conditions["all", "all"] = episodes
    summary, bins, reasons = [], [], []
    for (fleet, delay, arm), rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        values, calibration_rows = grouped_metrics(rows, budget)
        scope = {"fleet": fleet, "delay": delay, "arm": arm}
        summary.append(scope | values)
        bins.extend(scope | row for row in calibration_rows)
        counts = Counter()
        for episode in rows:
            for cycle in episode["cycles"]:
                counts.update(cycle["repair_reasons"])
        reasons.extend(scope | {"reason": reason, "count": count} for reason, count in sorted(counts.items()))
    differences = []
    rng = np.random.default_rng(918374)
    for target in ("DA", "DP", "DG"):
        if target not in protocol["arms"]:
            continue
        for (fleet, delay), rows in sorted(conditions.items(), key=lambda item: repr(item[0])):
            for reference in ("A5", "RCSR", "A6", "DA", "DP"):
                if reference != target and reference in protocol["arms"]:
                    differences.extend(paired_contrasts(rows, reference, fleet, delay, rng,
                                                       resamples=resamples, continuous_budget=budget,
                                                       target=target))
    write_csv(directory / "summary.csv", summary)
    write_csv(directory / "paired_differences.csv", differences)
    write_csv(directory / "calibration.csv", bins)
    write_csv(directory / "repair_diagnostics.csv", reasons)
    conclusions = {
        "validated_episodes": len(episodes), "validated_steps": sum(e["steps"] for e in episodes),
        "seed_clusters": len(protocol["seeds"]), "condition_count": len(protocol["fleets"]) * len(protocol["delays"]),
        "protocol_sha256": sha256((directory / "protocol.json").read_bytes()).hexdigest(),
        "episode_source_fingerprints_verified": all(e.get("protocol_sha256") for e in episodes),
        "current_source_files_verified": source_root is not None,
        "current_upstream_files_verified": upstream_root is not None,
        "bootstrap_resamples": resamples,
        "overall": {row["arm"]: row for row in summary if row["fleet"] == "all"},
        "overall_paired_differences": [row for row in differences if row["fleet"] == "all"],
        "metric_definitions": METRICS,
        "interpretation": [
            "Paired deltas and CIs use episode metrics, averaging conditions within seed and resampling seed clusters.",
            "Pooled completed-task P90 differs from the mean per-episode P90 used for paired contrasts.",
            "Per-cycle timing is reported both as an episode mean and a cycle-weighted pooled mean; per-step CPU includes planning cadence.",
            "Continuous calibration is available only for DA and its issued commands; baseline absence is null, not zero error.",
            "Brier changes across policies also reflect different event base rates and do not isolate predictor accuracy.",
            "Physical replay tracks filtered grid endpoints with delayed position/velocity telemetry for DA; task service remains grid based.",
            "A5 repair attempts count local repair calls; A6/DA attempts count evaluated alternatives. Acceptance fractions have different denominators.",
            "Group confidence intervals are exploratory and have no multiplicity adjustment.",
        ],
    }
    (directory / "conclusions.json").write_text(json.dumps(conclusions, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return conclusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-source", action="store_true", help="check the current BPC source against the run manifest")
    parser.add_argument("--upstream-root", type=Path, help="also verify the archived upstream source hashes")
    parser.add_argument("--allow-legacy-provenance", action="store_true", help="analyze development runs predating per-episode protocol fingerprints")
    args = parser.parse_args()
    result = summarize(args.directory, source_root=Path(__file__).resolve().parents[1] if args.verify_source else None,
                       upstream_root=args.upstream_root, require_source_id=not args.allow_legacy_provenance)
    print(f"Validated {result['validated_episodes']} episodes, {result['seed_clusters']} seed clusters; wrote upgrade summaries")


if __name__ == "__main__":
    main()
