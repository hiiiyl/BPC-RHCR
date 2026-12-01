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
