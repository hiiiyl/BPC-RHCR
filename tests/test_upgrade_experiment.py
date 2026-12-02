"""End-to-end controls for the paired upgrade evaluation."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest


@pytest.fixture
def experiment(tmp_path):
    if not os.environ.get("RCSR_REPO_ROOT"):
        pytest.skip("set RCSR_REPO_ROOT to compare the paired experiment runners")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import upgrade_experiment as upgrade
    import formal_experiment as frozen
    from urban_lifelong_planning.formal_random_tape import build_tape, write_tape

    tape = tmp_path / "paired_runner_contract.json"
    write_tape(tape, build_tape(9400, frozen.config_for(9400, 6, 24)))
    return upgrade, frozen, tape


def test_new_runner_preserves_every_frozen_a5_discrete_outcome(experiment):
    upgrade, frozen, tape = experiment
    before = frozen.run_episode(9400, 6, 2, "A5", 24, tape, 32)
    after = upgrade.run_episode(9400, 6, 2, "A5", 24, tape, 32, record_commands=True)
    for name in ("seed", "fleet", "delay", "steps", "samples", "tape_sha256",
                 "throughput", "responses", "unfinished_ages", "p90_response_time",
                 "safety_interventions", "grid_collisions",
                 "physical_pair_contacts", "physical_pair_near_misses",
                 "open_contact_free_close_approaches"):
        assert after[name] == before[name], name
    assert len(before["cycles"]) == len(after["cycles"])
    for old, new in zip(before["cycles"], after["cycles"]):
        for name, value in old.items():
            if name not in ("planning_cpu_ms", "planning_ms"):
                assert new[name] == value, (old["step"], name)
    assert len(after["commands"]) == 24
    assert [row["step"] for row in after["commands"]] == list(range(24))


def test_new_runner_preserves_complete_upstream_rcsr_commands_and_task_metrics(experiment):
    upgrade, _, tape = experiment
    from urban_lifelong_planning.revision_experiment import EpisodeSpec, run_episode

    expected, tasks, records = run_episode(EpisodeSpec(
        experiment="upgrade_baseline_contract", method="RCSR-Component-Task-History",
        seed=9400, delay=2, fleet=6, steps=24, goal_release=True,
        reference_policy="support_separated_forward_v1",
    ), tape)
    actual = upgrade.run_episode(9400, 6, 2, "RCSR", 24, tape, 32, record_commands=True)
    commands = actual["commands"]
    expected_refs = [tuple(row) for record in records for row in record["issued_references"]]
    expected_holds = [tuple(row) for record in records for row in record["issued_holds"]]
    expected_indices = [tuple(row) for record in records for row in record["issued_path_indices"]]
    assert [row["references"] for row in commands] == expected_refs
    assert [row["holds"] for row in commands] == expected_holds
    assert [row["indices"] for row in commands] == expected_indices
    assert actual["throughput"] == expected["throughput"]
    assert actual["steady_state_throughput"] == expected["steady_state_throughput"]
    assert actual["safety_interventions"] == expected["safety_intervention_count"]
    assert actual["grid_collisions"] == expected["collision_count"]
    assert actual["initial_cohort_completion_fraction"] == expected["initial_cohort_completion_fraction"]
    assert actual["initial_cohort_restricted_wait"] == expected["initial_cohort_restricted_wait_steps"]
    expected_responses = sorted(row["observed_duration"] for row in tasks if row["event_observed"])
    assert sorted(actual["responses"]) == expected_responses
