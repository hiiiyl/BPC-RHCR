import numpy as np

from bpc_rhcr import (
    AdaptiveCommitmentController,
    BPCController,
    ComponentFactor,
    ComponentPlanResult,
    JointBelief,
    JointBeliefPredictor,
    RiskAwareLocalRepair,
)


def test_local_repair_changes_only_risk_component():
    starts = ((0, 0), (2, 0), (5, 5))
    belief = JointBelief(
        agent_count=3,
        factors=(ComponentFactor.from_mapping((0, 1, 2), {starts: 1.0}),),
    )
    paths = (
        ((0, 0), (1, 0), (2, 0)),
        ((2, 0), (1, 0), (0, 0)),
        ((5, 5), (5, 4), (5, 3)),
    )
    goals = ((2, 0), (0, 0), (5, 3))
    buildings = np.zeros((7, 7), dtype=bool)
    predictor = JointBeliefPredictor(
        buildings, deviation_probability=0.0, samples=128, seed=13
    )
    before = predictor.predict(belief, paths, horizon=2)

    class FakeComponentPlanner:
        def plan_component(self, *, agent_ids, starts, goals, current_paths, buildings, horizon):
            assert agent_ids == frozenset((0, 1))
            return ComponentPlanResult(
                True,
                {1: ((2, 0), (2, 1), (1, 1))},
                frozenset(),
                "test repair",
            )

    repair = RiskAwareLocalRepair(
        predictor,
        risk_threshold=0.01,
        intervention_threshold=1.0,
        max_route_cost_increase=0.25,
        min_score_improvement=1e-4,
    )
    result = repair.repair(
        buildings=buildings,
        belief=belief,
        starts=starts,
        goals=goals,
        candidate_paths=paths,
        horizon=2,
        planner=FakeComponentPlanner(),
        initial_rollout=before,
    )
    assert result.repaired_components == ((0, 1),)
    assert result.paths[0] == paths[0]
    assert result.paths[2] == paths[2]
    assert result.paths[1] != paths[1]
    assert result.rollout_after.at(2).fleet_conflict_probability < result.rollout_before.at(2).fleet_conflict_probability


def test_bpc_controller_selects_adaptive_prefix_around_existing_rhcr():
    starts = ((0, 0), (2, 0))
    belief = JointBelief(
        agent_count=2,
        factors=(ComponentFactor.from_mapping((0, 1), {starts: 1.0}),),
    )
    paths = (
        ((0, 0), (1, 0), (2, 0)),
        ((2, 0), (1, 0), (0, 0)),
    )
    buildings = np.zeros((5, 5), dtype=bool)

    class FakeRHCR:
        last_plan_fallback = False

        def plan(self, buildings, positions, goals):
            return [list(path) for path in paths]

    predictor = JointBeliefPredictor(
        buildings, deviation_probability=0.0, samples=64, seed=2
    )
    controller = BPCController(
        predictor,
        AdaptiveCommitmentController((1, 2), risk_budget=0.05),
    )
    result = controller.plan_cycle(
        buildings=buildings,
        starts=starts,
        goals=((2, 0), (0, 0)),
        belief=belief,
        rhcr_planner=FakeRHCR(),
    )
    assert result.commitment.selected_horizon == 1
    assert result.command_references() == (((1, 0),), ((1, 0),))
