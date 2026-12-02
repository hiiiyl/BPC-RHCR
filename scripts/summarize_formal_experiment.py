"""Analyze a complete paired experiment and write inspectable tables."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np


METRICS = {
    "throughput": "completed tasks per simulator step",
    "p90_response_time": "P90 release-to-completion steps among completed tasks",
    "start_error": "mean fleet Euclidean planning-start error in cells",
    "safety_interventions": "UAV-steps where ordered filtering changed proposal",
    "planning_cpu_ms": "mean planning CPU milliseconds per cycle",
    "planning_ms": "mean planning wall milliseconds per cycle with concurrent workers",
    "grid_collisions": "discrete grid contact events",
    "physical_pair_contacts": "UAV-pair contact onsets in PD execution replay",
    "physical_pair_near_misses": "completed close encounters without UAV contact in PD replay",
    "physical_building_contacts": "UAV-building contact onsets in PD replay",
    "brier_first": "mean squared first-step pre-filter conflict forecast error",
    "brier_issued": "mean squared issued-prefix pre-filter conflict forecast error",
    "over_budget_rate": "fraction of planning cycles with selected risk above budget",
}
BINS = np.array([0., .01, .05, .10, .25, .50, .75, 1.])


def read_episodes(directory):
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    paths = directory / "episodes"
    episodes = {}
    expected = set(product(protocol["seeds"], protocol["fleets"], protocol["delays"], protocol["arms"]))
    for path in paths.glob("*.json"):
        episode = json.loads(path.read_text(encoding="utf-8"))
        key = tuple(episode[name] for name in ("seed", "fleet", "delay", "arm"))
        if key in episodes or key not in expected:
            raise ValueError(f"unexpected or duplicate episode {key}")
        episodes[key] = episode
    missing = expected - episodes.keys()
    if missing:
        raise ValueError(f"{len(episodes)}/{len(expected)} episodes available; missing {len(missing)}")
    for seed, fleet in product(protocol["seeds"], protocol["fleets"]):
        group = [episodes[seed, fleet, delay, arm] for delay, arm in product(protocol["delays"], protocol["arms"])]
        if len({episode["tape_sha256"] for episode in group}) != 1:
            raise ValueError(f"unpaired tapes for {(seed, fleet)}")
        for episode in group:
            if episode["steps"] != protocol["steps"] or episode["samples"] != protocol["samples"]:
                raise ValueError("episode dimensions differ from protocol")
            t = 0
            for cycle in episode["cycles"]:
                if t != cycle["step"]:
                    raise ValueError("non-contiguous execution records")
                h = str(cycle["issued"])
                p = list(cycle["risk"].values())
                if h not in cycle["outcome"] or h not in cycle["risk"] or any(not 0 <= v <= 1 for v in p):
                    raise ValueError("invalid calibrated forecast or outcome")
                if any(a > b + 1e-12 for a, b in zip(p, p[1:])):
                    raise ValueError("non-monotone forecast")
                if cycle["over_budget"] != (cycle["risk"][str(cycle["selected"])] > protocol["budget"]):
                    raise ValueError("inconsistent budget mark")
                t += cycle["issued"]
            if t != protocol["steps"]:
                raise ValueError("episode ended prematurely")
            if not np.isclose(episode["throughput"], len(episode["responses"]) / t):
                raise ValueError("throughput does not reconcile")
    return protocol, list(episodes.values())


def pairs(cycles, scope):
    for cycle in cycles:
        h = "1" if scope == "first" else str(cycle["issued"])
        yield cycle["risk"][h], cycle["outcome"][h]


def mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def episode_metrics(episode):
    cycles = episode["cycles"]
    metrics = {name: episode[name] for name in METRICS.keys() & episode.keys()}
    for name in ("start_error", "planning_ms", "planning_cpu_ms"):
        metrics[name] = mean(c[name] for c in cycles)
    metrics["over_budget_rate"] = mean(c["over_budget"] for c in cycles)
    for scope in ("first", "issued"):
        metrics[f"brier_{scope}"] = mean((p - y) ** 2 for p, y in pairs(cycles, scope))
    return metrics


def calibration(episodes, scope):
    observations = np.array([pair for episode in episodes for pair in pairs(episode["cycles"], scope)])
    bounds = np.minimum(np.searchsorted(BINS, observations[:, 0], side="right") - 1, len(BINS) - 2)
    bins = []
    ece = 0.
    for i, (left, right) in enumerate(zip(BINS, BINS[1:])):
        subset = observations[bounds == i]
        n = len(subset)
        forecast, observed = map(float, subset.mean(axis=0)) if n else (None, None)
        bins.append({"scope": scope, "lower": left, "upper": right, "n": n,
                     "mean_forecast": forecast, "event_rate": observed})
        if n:
            ece += n * abs(forecast - observed) / len(observations)
    return {
        "n": len(observations), "ece": ece,
        "brier": float(((observations[:, 0] - observations[:, 1]) ** 2).mean()),
        "mean_forecast": float(observations[:, 0].mean()),
        "observed": float(observations[:, 1].mean()),
    }, bins


def censor_aware_p90(completions, unfinished):
    events, censoring = Counter(completions), Counter(unfinished)
    at_risk = len(completions) + len(unfinished)
    survival = 1.
    for step in sorted(events.keys() | censoring.keys()):
        survival *= 1 - events[step] / at_risk
        if survival <= .1:
            return step
        at_risk -= events[step] + censoring[step]
    return None


def grouped_metrics(episodes):
    per_episode = [episode_metrics(row) for row in episodes]
    data = {name: mean(row[name] for row in per_episode) for name in METRICS}
    completions = [value for episode in episodes for value in episode["responses"]]
    cycles = [cycle for episode in episodes for cycle in episode["cycles"]]
    unfinished = [age for episode in episodes for age in episode["unfinished_ages"]]
    total_repair_attempts = sum(cycle["repair_attempts"] for cycle in cycles)
    repaired = sum(cycle["repairs_accepted"] for cycle in cycles)
    data.update({
        "episodes": len(episodes), "cycles": len(cycles),
        "completed": len(completions), "unfinished": len(unfinished),
        "censor_aware_p90": censor_aware_p90(completions, unfinished),
        "pooled_p90_response_time": float(np.percentile(completions, 90)) if completions else None,
        "over_budget_cycles": sum(c["over_budget"] for c in cycles),
        "over_budget_pooled_rate": sum(c["over_budget"] for c in cycles) / len(cycles),
        "raw_first_over_budget": sum(c["raw_first_risk"] > .05 for c in cycles),
        "repairs_accepted": repaired, "repair_attempts": total_repair_attempts,
        "repair_acceptance_fraction": repaired / total_repair_attempts if total_repair_attempts else None,
        "extra_first_holds": sum(c["extra_holds"] for c in cycles),
        "all_first_hold_cycles": sum(c["all_first_holds"] for c in cycles),
        "p95_planning_cpu_ms": float(np.percentile([c["planning_cpu_ms"] for c in cycles], 95)),
        "p95_planning_ms": float(np.percentile([c["planning_ms"] for c in cycles], 95)),
        "open_contact_free_close_approaches": sum(e["open_contact_free_close_approaches"] for e in episodes),
    })
    details = []
    for scope in ("first", "issued"):
        values, bins = calibration(episodes, scope)
        data.update({f"{key}_{scope}_pooled": value for key, value in values.items()})
        details.extend(bins)
    return data, details


def compare(episodes, methods, reference, fleet, delay, rng):
    by_arm = {arm: {} for arm in methods}
    seeds = sorted({episode["seed"] for episode in episodes})
    for episode in episodes:
        by_arm[episode["arm"]][episode["seed"], episode["fleet"], episode["delay"]] = episode_metrics(episode)
    out = []
    for arm in methods:
        if arm == reference:
            continue
        for metric in METRICS:
            by_seed = defaultdict(list)
            for key, row in by_arm[arm].items():
                target, base = row[metric], by_arm[reference][key][metric]
                if target is not None and base is not None:
                    by_seed[key[0]].append(target - base)
            ds = np.array([np.mean(by_seed[seed]) for seed in seeds if by_seed[seed]])
            if len(ds):
                if len(ds) > 1:
                    sampled = rng.integers(0, len(ds), size=(5000, len(ds)))
                    low, high = map(float, np.quantile(ds[sampled].mean(axis=1), [.025, .975]))
                else:
                    low, high = None, None
                delta = float(ds.mean())
            else:
                delta, low, high = None, None, None
            out.append({"fleet": fleet, "delay": delay, "arm": arm, "reference": reference,
                        "metric": metric, "paired_seeds": len(ds),
                        "paired_episodes": sum(map(len, by_seed.values())),
                        "delta": delta, "ci_lower": low, "ci_upper": high})
    return out


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    protocol, episodes = read_episodes(args.directory)
    groups = defaultdict(list)
    conditions = defaultdict(list)
    for row in episodes:
        fleet, delay, arm = row["fleet"], row["delay"], row["arm"]
        for group in ((fleet, delay, arm), ("all", "all", arm)):
            groups[group].append(row)
        conditions[fleet, delay].append(row)
    conditions["all", "all"] = episodes
    summary, bin_rows, reasons = [], [], []
    for (fleet, delay, arm), rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        values, bins = grouped_metrics(rows)
        scope = {"fleet": fleet, "delay": delay, "arm": arm}
        summary.append(scope | values)
        bin_rows.extend(scope | row for row in bins)
        counts = Counter()
        for row in rows:
            for cycle in row["cycles"]:
                counts.update(cycle["repair_reasons"])
        reasons.extend(scope | {"reason": name, "count": count} for name, count in counts.most_common())
    rng = np.random.default_rng(918374)
    differences = []
    for (fleet, delay), rows in sorted(conditions.items(), key=lambda item: repr(item[0])):
        for reference in ("A0", "A2"):
            if reference in protocol["arms"] and len(protocol["arms"]) > 1:
                differences.extend(compare(rows, protocol["arms"], reference, fleet, delay, rng))
    write_csv(args.directory / "summary.csv", summary)
    write_csv(args.directory / "calibration.csv", bin_rows)
    if reasons:
        write_csv(args.directory / "repair_diagnostics.csv", reasons)
    if differences:
        write_csv(args.directory / "paired_differences.csv", differences)
    print(f"Validated {len(episodes)} episodes, {len(groups)} summaries, {len(differences)} paired contrasts")


if __name__ == "__main__":
    main()
