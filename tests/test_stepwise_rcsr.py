"""Differential tests against the unchanged RCSR simulator."""
from pathlib import Path
import os

import numpy as np
import pytest

from bpc_rhcr import JointBeliefPredictor
from bpc_rhcr.integrations.rcsr_component import capture_task_history_posterior
from bpc_rhcr.motion import propose_joint_moves, resolve_joint_moves


@pytest.fixture
def upstream(monkeypatch):
    root = os.environ.get("RCSR_REPO_ROOT")
    if not root:
        pytest.skip("set RCSR_REPO_ROOT to compare against the original simulator")
    monkeypatch.syspath_prepend(str(Path(root) / "experiments" / "simulator" / "src"))


class TapeFrame:
    def __init__(self, deviations):
        self.draws = iter(deviations)

    def random(self):
        return 0.0 if next(self.draws) else 1.0


@pytest.mark.parametrize("delay", [0, 2, 4])
def test_rcsr_episode_step_by_step(upstream, monkeypatch, tmp_path, delay):
    from urban_lifelong_planning.formal_random_tape import build_tape, write_tape
    from urban_lifelong_planning.formal_tape_env import FormalTapeCityEnv
    from urban_lifelong_planning.lifelong_city_env import LifelongConfig
    from urban_lifelong_planning.revision_experiment import EpisodeSpec, run_episode

    seed, fleet, steps = 9400, 6, 24
    config = LifelongConfig(seed=seed, episode_steps=steps, num_drones=fleet,
                            active_targets=2 * fleet, initial_energy=1500.0)
    tape = build_tape(seed, config)
    path = tmp_path / "tape.json"
    write_tape(path, tape)
    executions = []
    proposals_seen = []
    original_step = FormalTapeCityEnv._execute_controlled_step
    original_resolve = FormalTapeCityEnv._resolve_moves

    def capture_resolve(env, proposals):
        proposals_seen.append(tuple(proposals))
        return original_resolve(env, proposals)

    def capture_step(env, references, deviation_probability, **kwargs):
        step, starts = env.step_id, tuple(env.positions)
        belief = Capture.last_instance.get_joint_belief()
        original_step(env, references, deviation_probability, **kwargs)
        executions.append((
            env.building_mask, step, starts, tuple(references), tuple(kwargs["hold_mask"]),
            tuple(env.positions), env.step_records[-1]["safety_conflict_hold_count"], belief,
        ))

    monkeypatch.setattr(FormalTapeCityEnv, "_resolve_moves", capture_resolve)
    monkeypatch.setattr(FormalTapeCityEnv, "_execute_controlled_step", capture_step)
    spec = EpisodeSpec(
        experiment="bpc_stepwise", method="RCSR-Component-Task-History", seed=seed,
        delay=delay, fleet=fleet, steps=steps, observational_probability_trace=True,
    )
    with capture_task_history_posterior() as Capture:
        _, _, planning = run_episode(spec, path)

    assert len(executions) == len(proposals_seen) == steps
    assert max(row["mean_aoi"] for row in planning) == delay
    index = 0
    for cycle in planning:
        frames = cycle["issued_references"]
        cycle_rows = executions[index : index + len(frames)]
        buildings, first_step, initial, _, _, _, _, belief = cycle_rows[0]
        expected = tuple(dict(items) for items in cycle["control_distributions"])
        for actual, recorded in zip(belief.marginals(), expected):
            assert actual == pytest.approx(recorded, abs=1e-8)
        predictor = JointBeliefPredictor(buildings, samples=32, seed=23)
        prediction = predictor.predict(belief, cycle["nominal_paths"], horizon=len(frames))
        modeled_holds = predictor._prepare_holds(cycle["nominal_paths"], len(frames), None, None)
        assert modeled_holds == tuple(map(tuple, cycle["issued_holds"]))
        risks = [prediction.at(h).fleet_conflict_probability for h in range(1, len(frames) + 1)]
        assert risks == sorted(risks)

        state = initial
        for j, row in enumerate(cycle_rows):
            _, step, starts, refs, holds, attained, interventions, current_belief = row
            assert current_belief is belief
            assert step == first_step + j
            assert state == starts
            assert refs == tuple(frames[j])
            assert holds == modeled_holds[j]
            proposals = propose_joint_moves(
                buildings, state, refs, holds, spec.p_true, TapeFrame(tape["execution_deviation"][step]),
            )
            assert proposals == proposals_seen[index + j], (delay, step)
            outcome = resolve_joint_moves(buildings, state, proposals, step + 1)
            assert outcome.positions == attained, (delay, step)
            assert len(outcome.intervention_agents) == interventions
            for agent, message in enumerate(cycle["attained_state_messages"][j]):
                assert message["position"] == outcome.positions[agent]
                assert message["timestamp"] == step + 1
            state = outcome.positions
        index += len(frames)


@pytest.mark.parametrize("starts, refs, holds, deviations, blocked, accepted", [
    (((0, 0), (2, 0)), ((1, 0), (1, 0)), (False, False), (0, 0), (), ((1, 0), (2, 0))),
    (((1, 1), (2, 2)), ((2, 2), (1, 1)), (False, False), (0, 0), (), ((1, 1), (2, 2))),
    (((0, 0), (1, 0)), ((1, 1), (0, 1)), (False, False), (0, 0), (), ((1, 1), (1, 0))),
    (((0, 0), (1, 0)), ((1, 0), (2, 0)), (False, False), (0, 0), (), ((0, 0), (2, 0))),
    (((0, 0), (3, 0)), ((1, 1), (2, 1)), (False, True), (0, 0), ((1, 0),), ((0, 1), (3, 0))),
    (((0, 0), (3, 0)), ((1, 1), (2, 1)), (False, False), (1, 0), (), ((0, 0), (2, 1))),
])
def test_ordered_filter_and_tracker_cases(upstream, starts, refs, holds, deviations, blocked, accepted):
    from types import SimpleNamespace
    from urban_lifelong_planning.lifelong_city_env import LifelongCityEnv
    from urban_lifelong_planning.rhcr_adapted import reference_projection

    buildings = np.zeros((5, 5), dtype=bool)
    for x, y in blocked:
        buildings[y, x] = True
    upstream_proposals = [
        start if hold or deviate else reference_projection(buildings, start, ref)
        for start, ref, hold, deviate in zip(starts, refs, holds, deviations)
    ]
    env = SimpleNamespace(positions=list(starts), building_mask=buildings)
    upstream_positions = LifelongCityEnv._resolve_moves(env, upstream_proposals)
    proposals = propose_joint_moves(buildings, starts, refs, holds, .25, TapeFrame(deviations))
    outcome = resolve_joint_moves(buildings, starts, proposals, 1)
    assert proposals == tuple(upstream_proposals)
    assert outcome.positions == tuple(upstream_positions) == accepted


@pytest.mark.parametrize("exact_limit", [3, 0])
def test_real_exact_and_particle_capture_preserve_joint_support(upstream, exact_limit):
    from urban_lifelong_planning.delayed_state_channel import StateMessage
    from urban_lifelong_planning.rhcr_adapted import IssuedPathAction
    from urban_lifelong_planning.task_history import TaskHistoryComponentEstimator
    from bpc_rhcr import capturing_estimator_class

    starts = ((0, 0), (2, 0))
    buildings = np.zeros((4, 4), dtype=bool)
    Capture = capturing_estimator_class(TaskHistoryComponentEstimator)
    estimator = Capture(buildings, .25, 256, exact_agent_limit=exact_limit)
    messages = [StateMessage(i, 0, p, 100, None, 0, -1) for i, p in enumerate(starts)]
    paths = [{1: [p, (1, 0)]} for p in starts]
    actions = [[IssuedPathAction(1, 1, 1, False)] for _ in starts]
    result = estimator.estimate(messages, paths, actions, 1, history_conditioning=True)
    belief = estimator.get_joint_belief(conditioned=True)
    assert len(belief.factors) == 1
    assert belief.factors[0].agent_ids == (0, 1)
    legal = {((1, 0), (2, 0)), ((0, 0), (1, 0)), starts}
    assert {state for state, _ in belief.factors[0].states} == legal
    observed = set(belief.sample(2000, np.random.default_rng(55)))
    assert observed == legal
    for actual, recorded in zip(belief.marginals(), result.distributions):
        assert actual == pytest.approx(dict(recorded))


def test_bpc_commands_close_the_loop_with_original_rcsr_execution(upstream, tmp_path, record_property):
    from urban_lifelong_planning.delayed_state_channel import DelayedStateChannel
    from urban_lifelong_planning.formal_random_tape import build_tape, write_tape
    from urban_lifelong_planning.formal_tape_env import FormalTapeCityEnv
    from urban_lifelong_planning.lifelong_city_env import LifelongConfig
    from urban_lifelong_planning.revision_experiment import supported_euclidean_medoid
    from urban_lifelong_planning.rhcr_adapted import (
        IssuedPathAction, RHCRAdapted, RHCRConfig, select_joint_starts, validate_joint_paths,
    )
    from urban_lifelong_planning.task_endpoint_conditioning import PublicTaskNotice
    from urban_lifelong_planning.task_history import TaskHistoryComponentEstimator, history_for_control
    from bpc_rhcr import (
        AdaptiveCommitmentController, BPCController, RiskAwareLocalRepair, capturing_estimator_class,
    )
    from bpc_rhcr.integrations import RHCRLocalPlannerAdapter

    seed, fleet, steps, delay = 9400, 6, 24, 2
    config = LifelongConfig(seed=seed, episode_steps=steps, num_drones=fleet,
                            active_targets=2 * fleet, initial_energy=1500.0)
    tape = build_tape(seed, config)
    path = tmp_path / "tape.json"
    write_tape(path, tape)
    env = FormalTapeCityEnv(config, path)
    channel = DelayedStateChannel(fleet, delay)
    channel.bootstrap(env._state_messages(0, 0))
    estimator = capturing_estimator_class(TaskHistoryComponentEstimator)(env.building_mask, .25, 256)
    predictor = JointBeliefPredictor(env.building_mask, samples=128)
    class RecordingPlanner(RHCRAdapted):
        def plan(self, buildings, starts, goals):
            paths = super().plan(buildings, starts, goals)
            self.last_plan_paths = tuple(tuple(path) for path in paths)
            return paths

    planner = RecordingPlanner(RHCRConfig(planning_window=8, execution_horizon=2), goal_radius=config.goal_radius)
    local_planner = RHCRLocalPlannerAdapter(goal_radius=config.goal_radius)
    controller = BPCController(
        predictor, AdaptiveCommitmentController((1, 2, 4), .05),
        repair_engine=RiskAwareLocalRepair(predictor),
    )
    ledgers = [[] for _ in range(fleet)]
    paths = [{} for _ in range(fleet)]
    plan_id = 0
    observed_aoi = []
    selected_horizons = []
    budget_breaches = 0
    local_repairs = 0

    def notice(target):
        return PublicTaskNotice(target.target_id, tuple(target.position), target.assigned_uav,
                                target.assignment_step, target.completion_step)

    while env.step_id < steps:
        cycle_start = env.step_id
        channel.deliver(cycle_start)
        messages = channel.planner_states(cycle_start)
        assert all(message.timestamp == max(0, cycle_start - delay) for message in messages)
        observed_aoi.append(cycle_start - messages[0].timestamp)
        prior = estimator.estimate(messages, paths, ledgers, cycle_start)
        estimate, _ = history_for_control(
            estimator, prior, messages, paths, ledgers, cycle_start,
            active=tuple(map(notice, env.target_pool.active.values())),
            completed=tuple(map(notice, env.target_pool.completed)),
            assignments=dict(env.assignments), service_radius=config.goal_radius,
        )
        belief = estimator.get_joint_belief()
        distributions = [dict(items) for items in estimate.distributions]
        for actual, recorded in zip(belief.marginals(), distributions):
            assert actual == pytest.approx(recorded)
        starts = [supported_euclidean_medoid(items) for items in distributions]
        if len(set(starts)) != fleet:
            starts = select_joint_starts(distributions, env.building_mask)
        env._allocate_idle([m.position for m in messages])
        goals = [env.target_pool.active[env.assignments[i]].position if i in env.assignments
                 else starts[i] for i in range(fleet)]
        plan = controller.plan_cycle(buildings=env.building_mask, starts=starts, goals=goals,
                                     belief=belief, rhcr_planner=planner, local_planner=local_planner)
        assert validate_joint_paths(env.building_mask, list(plan.paths), starts, horizon=8)
        selected_horizons.append(plan.commitment.selected_horizon)
        assert plan.commitment.over_budget == (plan.commitment.selected_risk > .05)
        budget_breaches += plan.commitment.over_budget
        if plan.repair is not None:
            local_repairs += len(plan.repair.repaired_components)
            changed = {i for component in plan.repair.repaired_components for i in component}
            for i in set(range(fleet)) - changed:
                assert plan.paths[i] == tuple(planner.last_plan_paths[i])
        for i, candidate in enumerate(plan.paths):
            paths[i][plan_id] = candidate

        reached = [0] * fleet
        for j, (references, holds) in enumerate(zip(zip(*plan.command_references()), plan.issued_holds), 1):
            if env.step_id == steps:
                break
            step, positions = env.step_id, tuple(env.positions)
            for i, hold in enumerate(holds):
                ledgers[i].append(IssuedPathAction(step + 1, plan_id, j, hold))
            proposals = propose_joint_moves(
                env.building_mask, positions, references, holds, .25,
                TapeFrame(tape["execution_deviation"][step]),
            )
            outcome = resolve_joint_moves(env.building_mask, positions, proposals, step + 1)
            env._execute_controlled_step(list(references), .25, hold_mask=list(holds))
            assert tuple(env.positions) == outcome.positions
            assert env.step_records[-1]["safety_conflict_hold_count"] == len(outcome.intervention_agents)
            for i, hold in enumerate(holds):
                if not hold and env.positions[i] == references[i]:
                    reached[i] = j
            channel.send(env._state_messages(env.step_id, j, plan_id, reached))
        plan_id += 1

    assert env.step_id == steps
    assert max(observed_aoi) == delay
    assert len(set(selected_horizons)) > 1
    record_property("bpc_commitment_horizons", selected_horizons)
    record_property("bpc_budget_breaches", budget_breaches)
    record_property("bpc_accepted_repairs", local_repairs)


def test_actual_rhcr_local_repair_removes_risk_and_preserves_fixed_path(upstream):
    from urban_lifelong_planning.rhcr_adapted import validate_joint_paths
    from bpc_rhcr import ComponentFactor, JointBelief, RiskAwareLocalRepair
    from bpc_rhcr.integrations import RHCRLocalPlannerAdapter

    buildings = np.zeros((8, 8), dtype=bool)
    starts = [(1, 1), (3, 1), (6, 6)]
    goals = [(1, 3), (3, 3), (6, 4)]
    paths = (
        ((1, 1), (0, 2), (1, 3)),
        ((3, 1), (3, 2), (3, 3)),
        ((6, 6), (6, 5), (6, 4)),
    )
    assert validate_joint_paths(buildings, list(paths), starts, horizon=2)
    actual = ((1, 1), (0, 2), (6, 6))
    belief = JointBelief(3, (ComponentFactor.from_mapping((0, 1, 2), {actual: 1.0}),))
    predictor = JointBeliefPredictor(buildings, deviation_probability=0, samples=8)
    result = RiskAwareLocalRepair(predictor).repair(
        buildings=buildings, belief=belief, starts=starts, goals=goals,
        candidate_paths=paths, horizon=1, planner=RHCRLocalPlannerAdapter(goal_radius=0),
    )
    assert result.repaired_components == ((0, 1),)
    assert result.paths[2] == paths[2]
    assert validate_joint_paths(buildings, list(result.paths), starts, horizon=2)
    assert result.rollout_before.at(1).fleet_conflict_probability == 1
    assert result.rollout_after.at(1).fleet_conflict_probability == 0
