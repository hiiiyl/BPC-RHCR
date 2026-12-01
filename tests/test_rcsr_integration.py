"""Smoke-test the real accepted RCSR estimator when its checkout is supplied."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(
    not os.environ.get("RCSR_REPO_ROOT"),
    reason="set RCSR_REPO_ROOT to run the upstream RCSR integration smoke test",
)
def test_real_component_task_history_estimator_exports_joint_posterior(tmp_path):
    repo_root = Path(os.environ["RCSR_REPO_ROOT"]).resolve()
    simulator_src = repo_root / "experiments" / "simulator" / "src"
    assert simulator_src.is_dir()
    sys.path.insert(0, str(simulator_src))

    from urban_lifelong_planning.formal_random_tape import build_tape, write_tape
    from urban_lifelong_planning.lifelong_city_env import LifelongConfig
    from urban_lifelong_planning.revision_experiment import EpisodeSpec, run_episode
    from bpc_rhcr.integrations.rcsr_component import capture_task_history_posterior

    seed = 9400
    fleet = 6
    steps = 24
    config = LifelongConfig(
        seed=seed,
        episode_steps=steps,
        num_drones=fleet,
        active_targets=2 * fleet,
        initial_energy=1500.0,
    )
    tape_path = tmp_path / "bpc_capture_smoke_tape.json"
    write_tape(tape_path, build_tape(seed, config))

    spec = EpisodeSpec(
        experiment="bpc_component_capture_smoke",
        method="RCSR-Component-Task-History",
        seed=seed,
        delay=2,
        fleet=fleet,
        steps=steps,
        observational_probability_trace=True,
    )
    with capture_task_history_posterior() as Capture:
        summary, tasks, planning = run_episode(spec, tape_path)
        estimator = Capture.last_instance
        assert estimator is not None
        belief = estimator.get_joint_belief()

    assert belief.agent_count == spec.fleet
    assert sorted(
        agent_id for factor in belief.factors for agent_id in factor.agent_ids
    ) == list(range(spec.fleet))
    assert planning
    assert belief.support_size >= 1

    captured_marginals = belief.marginals()
    recorded = planning[-1]["control_distributions"]
    assert len(recorded) == spec.fleet
    for agent_id, items in enumerate(recorded):
        record_distribution = {tuple(point): float(mass) for point, mass in items}
        assert record_distribution.keys() == captured_marginals[agent_id].keys()
        for point, mass in record_distribution.items():
            assert mass == pytest.approx(captured_marginals[agent_id][point], abs=1e-8)



@pytest.mark.skipif(
    not os.environ.get("RCSR_REPO_ROOT"),
    reason="set RCSR_REPO_ROOT to run the upstream RHCR adapter smoke test",
)
def test_local_repair_adapter_uses_original_rhcr_and_keeps_fixed_path_unchanged():
    repo_root = Path(os.environ["RCSR_REPO_ROOT"]).resolve()
    sys.path.insert(0, str(repo_root / "experiments" / "simulator" / "src"))

    import numpy as np
    from urban_lifelong_planning.rhcr_adapted import validate_joint_paths
    from bpc_rhcr.integrations import RHCRLocalPlannerAdapter

    buildings = np.zeros((12, 12), dtype=bool)
    starts = ((0, 0), (0, 5), (10, 10))
    goals = ((4, 0), (4, 5), (10, 6))
    current_paths = (
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 5), (1, 5), (2, 5), (3, 5), (4, 5)),
        ((10, 10), (10, 9), (10, 8), (10, 7), (10, 6)),
    )
    adapter = RHCRLocalPlannerAdapter(goal_radius=0.0)
    result = adapter.plan_component(
        agent_ids=frozenset((0, 1)),
        starts=starts,
        goals=goals,
        current_paths=current_paths,
        buildings=buildings,
        horizon=4,
    )
    assert result.success, result.reason
    assert set(result.paths) == {0, 1}
    assert current_paths[2] == ((10, 10), (10, 9), (10, 8), (10, 7), (10, 6))
    updated = [list(path) for path in current_paths]
    for agent_id, path in result.paths.items():
        updated[agent_id] = list(path)
    assert validate_joint_paths(
        buildings, updated, list(starts), horizon=4, forbid_following=False
    )



@pytest.mark.skipif(
    not os.environ.get("RCSR_REPO_ROOT"),
    reason="set RCSR_REPO_ROOT to run the upstream BPC/RHCR orchestration smoke test",
)
def test_bpc_controller_runs_a_full_cycle_with_original_rhcr():
    repo_root = Path(os.environ["RCSR_REPO_ROOT"]).resolve()
    sys.path.insert(0, str(repo_root / "experiments" / "simulator" / "src"))

    import numpy as np
    from urban_lifelong_planning.rhcr_adapted import RHCRAdapted, RHCRConfig, validate_joint_paths
    from bpc_rhcr import (
        AdaptiveCommitmentController,
        BPCController,
        ComponentFactor,
        JointBelief,
        JointBeliefPredictor,
        RiskAwareLocalRepair,
    )
    from bpc_rhcr.integrations import RHCRLocalPlannerAdapter

    buildings = np.zeros((12, 12), dtype=bool)
    starts = ((0, 0), (0, 5), (10, 10))
    goals = ((4, 0), (4, 5), (10, 6))
    belief = JointBelief(
        agent_count=3,
        factors=(ComponentFactor.from_mapping((0, 1, 2), {starts: 1.0}),),
    )
    predictor = JointBeliefPredictor(
        buildings, deviation_probability=0.25, samples=128, seed=23
    )
    repair_engine = RiskAwareLocalRepair(
        predictor, risk_threshold=0.05, intervention_threshold=0.10
    )
    controller = BPCController(
        predictor,
        AdaptiveCommitmentController((1, 2, 4), risk_budget=1.0),
        repair_engine=repair_engine,
    )
    rhcr = RHCRAdapted(
        RHCRConfig(planning_window=4, execution_horizon=2),
        goal_radius=0.0,
    )
    result = controller.plan_cycle(
        buildings=buildings,
        starts=starts,
        goals=goals,
        belief=belief,
        rhcr_planner=rhcr,
        local_planner=RHCRLocalPlannerAdapter(goal_radius=0.0),
    )
    assert not result.rhcr_fallback
    assert result.commitment.selected_horizon == 4
    assert validate_joint_paths(
        buildings, [list(path) for path in result.paths], list(starts),
        horizon=4, forbid_following=False
    )
