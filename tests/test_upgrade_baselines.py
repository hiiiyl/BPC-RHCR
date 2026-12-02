"""Guard the exact baseline command contracts used by upgrade experiments."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("upgrade_baselines", ROOT / "scripts" / "upgrade_baselines.py")
BASELINES = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BASELINES
SPEC.loader.exec_module(BASELINES)


@pytest.fixture
def upstream():
    location = os.environ.get("RCSR_REPO_ROOT")
    if not location:
        pytest.skip("set RCSR_REPO_ROOT to verify the complete upstream RCSR baseline")
    sys.path.insert(0, str(Path(location).resolve() / "experiments" / "simulator" / "src"))
    from urban_lifelong_planning.belief_reference_control import SeparatedForwardReferenceControl
    from urban_lifelong_planning.belief_goal_release import goal_release_mask

    return SeparatedForwardReferenceControl, goal_release_mask


def test_full_rcsr_matches_upstream_forward_and_goal_release(upstream):
    control, goal_release = upstream
    buildings = np.zeros((16, 16), dtype=bool)
    # Agent zero has terminal padding but a lagging posterior; agent one has
    # room to advance a reference. They are sufficiently far apart for both
    # policies to activate without relying on fabricated independent coupling.
    beliefs = [{(1, 1): .5, (3, 3): .5}, {(12, 10): .5, (13, 10): .5}]
    goals = ((3, 3), (9, 14))
    paths = (((3, 3),) * 9,
             ((13, 10), (12, 11), (11, 12), (10, 13), (9, 14), (9, 14), (9, 14), (9, 14), (9, 14)))
    assigned = {0, 1}
    expected_release = goal_release(beliefs, goals, paths, assigned, 2)
    expected_indices, expected_holds, expected_diag = control(buildings).choose(
        beliefs, goals, paths, assigned, expected_release, 2)
    decision = BASELINES.RCSRBaselineCommands(buildings).choose(beliefs, goals, paths, assigned)
    assert decision.release == tuple(expected_release)
    assert decision.release[0]
    assert decision.indices == tuple(map(tuple, expected_indices))
    assert decision.holds == tuple(map(tuple, expected_holds))
    assert decision.diagnostics["forward_changed_references"] > 0
    for key, value in expected_diag.items():
        assert decision.diagnostics[key] == value
    for j, row in enumerate(decision.indices):
        assert decision.references[j] == tuple(paths[i][row[i]] for i in range(len(paths)))


def test_full_rcsr_nominal_waits_and_failed_plan_do_not_forward(upstream):
    buildings = np.zeros((8, 8), dtype=bool)
    beliefs = [{(1, 1): .5, (2, 1): .5}]
    paths = (((2, 1), (2, 1), (3, 1), (4, 1)),)
    adapter = BASELINES.RCSRBaselineCommands(buildings)
    fallback = adapter.choose(beliefs, ((7, 1),), paths, {0}, planner_fallback=True)
    assert fallback.indices == ((1,), (2,))
    assert fallback.holds == ((True,), (False,))
    failed = adapter.choose(beliefs, ((7, 1),), (((2, 1), (2, 1)),), {0}, failed=True)
    assert failed.selected_horizon == 1
    assert failed.holds == ((True,),)
    assert failed.references == (((2, 1),),)


def test_adapter_reproduces_every_issued_command_of_upstream_episode(upstream, tmp_path):
    from urban_lifelong_planning.formal_random_tape import build_tape, write_tape
    from urban_lifelong_planning.lifelong_city_env import LifelongConfig
    from urban_lifelong_planning.revision_experiment import EpisodeSpec, run_episode

    setup = LifelongConfig(seed=9400, episode_steps=24, num_drones=6,
                          active_targets=12, initial_energy=1500.)
    tape = build_tape(9400, setup)
    tape_path = tmp_path / "reference_baseline.json"
    write_tape(tape_path, tape)
    _, tasks, records = run_episode(EpisodeSpec(
        experiment="upgrade_baseline_contract", method="RCSR-Component-Task-History",
        seed=9400, delay=2, fleet=6, steps=24, goal_release=True,
        reference_policy="support_separated_forward_v1", observational_probability_trace=True,
    ), tape_path)
    adapter = BASELINES.RCSRBaselineCommands(np.array(tape["initial_state"]["building_mask"], bool))
    assert records
    for record in records:
        now = record["step"]
        assigned = {task["assigned_uav"] for task in tasks
                    if task["assignment_step"] is not None and task["assignment_step"] <= now
                    and (task["completion_step"] is None or task["completion_step"] > now)}
        beliefs = [dict(items) for items in record["control_distributions"]]
        decision = adapter.choose(
            beliefs, record["control_goals"], record["nominal_paths"], assigned,
            failed=bool(record["planning_failure"]),
            planner_fallback=bool(record["planner_wait_fallback"]),
        )
        issued = len(record["issued_path_indices"])
        assert decision.indices[:issued] == tuple(map(tuple, record["issued_path_indices"]))
        assert decision.holds[:issued] == tuple(map(tuple, record["issued_holds"]))
        assert decision.references[:issued] == tuple(map(tuple, record["issued_references"]))
        assert decision.diagnostics["goal_release_agent_count"] == record["goal_release_agent_count"]


def test_frozen_a5_matches_original_forecast_and_dispatch():
    from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor
    from bpc_rhcr.short_horizon import FirstStepRisk, choose_first_holds
    from bpc_rhcr.short_repair import repair_first_prefix
    from bpc_rhcr.risk_aware_local_repair import ComponentPlanResult

    buildings = np.zeros((8, 8), dtype=bool)
    starts = ((1, 1), (3, 1), (6, 6))
    paths = (((1, 1), (0, 2), (1, 3), (1, 4), (1, 5)),
             ((3, 1), (3, 2), (3, 3), (3, 4), (3, 5)),
             ((6, 6), (6, 5), (6, 4), (6, 3), (6, 2)))
    goals = tuple(path[-1] for path in paths)
    belief = JointBelief(3, (ComponentFactor.from_mapping(range(3), {
        ((1, 1), (0, 2), (6, 6)): 1.}),))
    predictor = JointBeliefPredictor(buildings, samples=48, seed=91)

    class SamePlanner:
        def plan_component(self, *, agent_ids, current_paths, **kwargs):
            return ComponentPlanResult(True, {i: current_paths[i] for i in agent_ids})

    model = FirstStepRisk(predictor, belief, goals, seed=91, samples=48)
    repair = repair_first_prefix(predictor, belief, paths, starts, goals, SamePlanner(), model)
    expected_holds = predictor._prepare_holds(repair.paths, 4, None, None)
    first_holds, _, _ = choose_first_holds(model, tuple(path[1] for path in repair.paths),
                                          expected_holds[0], .05)
    expected_holds = (first_holds, *expected_holds[1:])
    rollout = predictor.predict(belief, repair.paths, horizon=4, explicit_holds=expected_holds)
    empirical = rollout.at(1).fleet_conflict_probability
    first = model.evaluate(tuple(path[1] for path in repair.paths), first_holds)[0]
    expected = {h: first + (1 - first) * (
        (rollout.at(h).fleet_conflict_probability - empirical) / (1 - empirical)
        if empirical < 1 else float(h > 1)) for h in range(1, 5)}
    decision = BASELINES.frozen_a5_decision(
        predictor, belief, paths, starts, goals, SamePlanner(), assigned=range(3))
    assert decision.paths == repair.paths
    assert decision.holds == expected_holds
    assert decision.risks == expected
    assert decision.selected_horizon == max((h for h in (1, 2, 4) if expected[h] <= .05), default=1)
    assert decision.accepted == repair.accepted
    assert decision.attempts == repair.attempted_components


def test_frozen_a5_failed_plan_is_one_explicit_hold():
    from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor

    belief = JointBelief(1, (ComponentFactor.from_mapping((0,), {((1, 1),): 1.}),))
    predictor = JointBeliefPredictor(np.zeros((4, 4), dtype=bool), samples=16)
    decision = BASELINES.frozen_a5_decision(
        predictor, belief, (((1, 1), (1, 1)),), ((1, 1),), ((3, 3),), None, failed=True)
    assert decision.selected_horizon == 1
    assert decision.holds == ((True,),)
    assert decision.risks == {1: 0.}
    assert decision.attempts == 0


def test_explicit_command_forecast_matches_audited_path_predictor():
    from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor

    buildings = np.zeros((7, 7), bool)
    belief = JointBelief(2, (ComponentFactor.from_mapping((0, 1), {
        ((1, 1), (3, 1)): .6, ((1, 2), (3, 2)): .4}),))
    paths = (((1, 1), (2, 2), (2, 3), (3, 3)),
             ((3, 1), (2, 2), (1, 2), (1, 3)))
    holds = ((False, False), (True, False), (False, False))
    predictor = JointBeliefPredictor(buildings, samples=71, seed=917)
    expected = predictor.predict(belief, paths, horizon=3, explicit_holds=holds)
    references = tuple(zip(*(path[1:] for path in paths)))
    actual = BASELINES.forecast_commands(predictor, belief, references, holds)
    assert actual == {h: expected.at(h).fleet_conflict_probability for h in (1, 2, 3)}
    assert BASELINES.forecast_commands(predictor, belief, references[:1], holds[:1])[1] == actual[1]


def test_explicit_command_forecast_projects_forward_references_one_step():
    from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor

    belief = JointBelief(2, (ComponentFactor.from_mapping((0, 1), {((0, 0), (1, 0)): 1.}),))
    predictor = JointBeliefPredictor(np.zeros((6, 6), bool), samples=1, deviation_probability=0.)
    # The first UAV's distant reference projects into the second UAV's start.
    # It is an occupied-start event even though the references themselves differ.
    risks = BASELINES.forecast_commands(predictor, belief, (((4, 0), (4, 1)),), ((False, False),))
    assert risks == {1: 1.}
