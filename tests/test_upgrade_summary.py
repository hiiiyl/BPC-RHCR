from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_upgrade_experiment import grouped_metrics, paired_contrasts, read_episodes, summarize


def _physical_risk(h):
    return {"horizon": h, "contact_probability": .1, "close_probability": .25,
            "obstacle_probability": .1, "boundary_probability": 0., "unsafe_probability": .3}


def _episode(seed, fleet, delay, arm, tape_hash, protocol_hash):
    cycles = []
    for step in (0, 2):
        cycles.append({
            "step": step, "selected": 2, "issued": 2,
            "risk": {"1": 0., "2": 0.}, "outcome": {"1": 0, "2": 0}, "over_budget": False,
            "raw_first_risk": 0., "start_error": .2,
            "planning_cpu_ms": 10., "planning_ms": 12.,
            "repair_attempts": 0, "repairs_accepted": 0, "repair_reasons": {},
            "extra_holds": 0, "all_first_holds": False,
            "model_budget_feasible": False if arm == "DA" else True if arm == "A6" else None,
            "continuous_risk": {str(h): _physical_risk(h) for h in (1, 2)} if arm == "DA" else {},
            "continuous_outcome": {
                "1": {"contact": 0, "close": 0, "obstacle": 0, "boundary": 0, "unsafe": 0},
                "2": {"contact": 0, "close": 1, "obstacle": 0, "boundary": 0, "unsafe": 1}},
            "telemetry_step": max(0, step - delay) if arm == "DA" else None,
        })
    responses = [1, 2] if arm == "DA" else [2]
    return {
        "seed": seed, "fleet": fleet, "delay": delay, "arm": arm,
        "steps": 4, "samples": 8, "tape_sha256": tape_hash, "protocol_sha256": protocol_hash,
        "throughput": len(responses) / 4, "responses": responses, "unfinished_ages": [4, 2],
        "p90_response_time": float(np.percentile(responses, 90)), "safety_interventions": 1,
        "grid_collisions": 0, "physical_pair_contacts": 0, "physical_pair_near_misses": 2,
        "physical_building_contacts": 0, "physical_boundary_contacts": 0,
        "open_contact_free_close_approaches": 0, "steady_state_throughput": len(responses) / 4,
        "initial_cohort_completion_fraction": .5, "initial_cohort_restricted_wait": 3., "cycles": cycles,
    }


def _write_study(tmp_path):
    protocol = {"version": "dynamics-upgrade-v1", "seeds": [11, 12], "fleets": [2, 3], "delays": [2, 4],
                "arms": ["RCSR", "A5", "A6", "DA"], "steps": 4, "samples": 8, "budget": .05,
                "controller_config": {"repair": {"continuous_budget": .05, "discrete_budget": .05}},
                "source_sha256": {"src/dummy.py": sha256(b"abc").hexdigest()}}
    (tmp_path / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    protocol_hash = sha256((tmp_path / "protocol.json").read_bytes()).hexdigest()
    (tmp_path / "tapes").mkdir()
    (tmp_path / "episodes").mkdir()
    for seed, fleet in product(protocol["seeds"], protocol["fleets"]):
        payload = {"metadata": {"seed": seed, "uav_count": fleet, "episode_steps": 4}, "values": [1, 2, 3]}
        tape_hash = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
        payload["metadata"]["payload_sha256"] = tape_hash
        (tmp_path / "tapes" / f"n{fleet}_s{seed}.json").write_text(json.dumps(payload), encoding="utf-8")
        for delay, arm in product(protocol["delays"], protocol["arms"]):
            episode = _episode(seed, fleet, delay, arm, tape_hash, protocol_hash)
            (tmp_path / "episodes" / f"n{fleet}_d{delay}_s{seed}_{arm}.json").write_text(json.dumps(episode), encoding="utf-8")
    return protocol


def _mutate_episode(tmp_path, operation, arm="DA"):
    path = next((tmp_path / "episodes").glob(f"*_{arm}.json"))
    episode = json.loads(path.read_text())
    operation(episode)
    path.write_text(json.dumps(episode))


def test_complete_study_reports_counts_units_and_null_baseline_calibration(tmp_path):
    _write_study(tmp_path)
    result = summarize(tmp_path, resamples=200)
    assert result["validated_episodes"] == 32
    assert result["seed_clusters"] == 2 and result["condition_count"] == 4
    assert result["episode_source_fingerprints_verified"] is True
    da, a5 = result["overall"]["DA"], result["overall"]["A5"]
    assert da["physical_pair_near_misses_total"] == 16
    assert da["physical_pair_near_misses_per_episode"] == 2
    assert da["planning_cpu_ms_per_cycle_pooled"] == 10
    assert da["planning_cpu_ms_per_step"] == da["planning_cpu_ms_per_step_pooled"] == 5
    assert da["continuous_contact_brier_first"] == pytest.approx(.01)
    assert a5["continuous_contact_brier_first"] is None
    assert a5["continuous_unsafe_budget_cycles"] is None
    assert a5["model_budget_feasible_rate"] is None
    contrasts = result["overall_paired_differences"]
    throughput = next(row for row in contrasts if row["reference"] == "A5" and row["metric"] == "throughput")
    assert throughput["delta"] == .25
    assert throughput["paired_seeds"] == 2 and throughput["paired_episodes"] == 8
    assert not any(row["metric"].startswith("continuous_contact_brier") for row in contrasts)
    for name in ("summary.csv", "paired_differences.csv", "calibration.csv", "conclusions.json"):
        assert (tmp_path / name).is_file()


@pytest.mark.parametrize("change,match", [
    (lambda e: e.update(protocol_sha256="bad"), "fingerprint"),
    (lambda e: e["cycles"][0].update(model_budget_feasible=True), "feasibility"),
    (lambda e: e["cycles"][0].update(telemetry_step=1), "telemetry"),
    (lambda e: e["cycles"][0]["continuous_outcome"]["2"].update(unsafe=0), "unions"),
    (lambda e: e["cycles"][0]["continuous_risk"]["2"].update(close_probability=.05), "monotone"),
])
def test_invalid_provenance_control_or_physical_records_are_rejected(tmp_path, change, match):
    _write_study(tmp_path)
    _mutate_episode(tmp_path, change)
    with pytest.raises(ValueError, match=match):
        read_episodes(tmp_path)


def test_duplicate_and_missing_episodes_are_rejected(tmp_path):
    _write_study(tmp_path)
    episode = next((tmp_path / "episodes").glob("*.json"))
    duplicate = episode.with_name("duplicate.json")
    duplicate.write_bytes(episode.read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        read_episodes(tmp_path)
    duplicate.unlink()
    episode.unlink()
    with pytest.raises(ValueError, match="missing"):
        read_episodes(tmp_path)


def test_archived_tape_payload_and_current_source_are_hash_verified(tmp_path):
    _write_study(tmp_path)
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    file = source / "src/dummy.py"
    file.write_bytes(b"abc")
    read_episodes(tmp_path, source_root=source)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source hash mismatch"):
        read_episodes(tmp_path, source_root=source)
    tape = next((tmp_path / "tapes").glob("*.json"))
    payload = json.loads(tape.read_text())
    payload["values"][0] = 99
    tape.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="tape content hash"):
        read_episodes(tmp_path)


def test_physical_event_trace_must_reconcile_with_event_totals(tmp_path):
    _write_study(tmp_path)
    _mutate_episode(tmp_path, lambda e: e.update(physical_event_trace=[]))
    with pytest.raises(ValueError, match="trace does not reconcile"):
        read_episodes(tmp_path)


def test_calibration_scores_issued_prefix_when_last_selected_prefix_is_truncated(tmp_path):
    _write_study(tmp_path)

    def truncate(episode):
        cycle = episode["cycles"][-1]
        cycle["selected"] = 4
        cycle["risk"].update({"3": 0., "4": 0.})
        for h in (3, 4):
            cycle["continuous_risk"][str(h)] = {
                "horizon": h, "contact_probability": .8, "close_probability": .9,
                "obstacle_probability": .1, "boundary_probability": 0., "unsafe_probability": .9}

    _mutate_episode(tmp_path, truncate)
    _, episodes = read_episodes(tmp_path)
    da = [e for e in episodes if e["arm"] == "DA"]
    values, _ = grouped_metrics(da)
    # Real execution issued two steps. The .8 forecast for an unexecuted fourth
    # step must never be paired with the observed two-step zero-contact label.
    assert values["continuous_contact_brier_issued"] == pytest.approx(.01)


def test_bootstrap_resamples_seed_clusters_not_individual_condition_episodes():
    episodes = []
    for seed, delay, arm in product((11, 12), range(9), ("A5", "DA")):
        episode = _episode(seed, 2, delay, arm, "tape", "source")
        episode["throughput"] = 2. if seed == 12 and arm == "DA" else 0.
        episodes.append(episode)
    rows = paired_contrasts(episodes, "A5", "all", "all", np.random.default_rng(13))
    row = next(row for row in rows if row["metric"] == "throughput")
    assert row["paired_seeds"] == 2 and row["paired_episodes"] == 18
    assert row["delta"] == 1
    assert (row["ci_lower"], row["ci_upper"]) == (0, 2)


def test_legacy_development_provenance_is_an_explicit_opt_in(tmp_path):
    _write_study(tmp_path)
    _mutate_episode(tmp_path, lambda e: e.pop("protocol_sha256"))
    with pytest.raises(ValueError, match="fingerprint"):
        read_episodes(tmp_path)
    read_episodes(tmp_path, require_source_id=False)
