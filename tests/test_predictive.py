import numpy as np
import pytest

from bpc_rhcr import (
    AdaptiveCommitmentController,
    ComponentFactor,
    JointBelief,
    JointBeliefPredictor,
    build_risk_conflict_graph,
)


def make_belief(positions):
    return JointBelief(
        agent_count=len(positions),
        factors=(
            ComponentFactor.from_mapping(
                tuple(range(len(positions))),
                {tuple(positions): 1.0},
            ),
        ),
    )


def test_vertex_conflict_probability_and_filter_intervention():
    belief = make_belief(((0, 0), (2, 0)))
    paths = [
        [(0, 0), (1, 0), (1, 1)],
        [(2, 0), (1, 0), (2, 1)],
    ]
    predictor = JointBeliefPredictor(
        np.zeros((6, 6), dtype=bool), deviation_probability=0.0, samples=64, seed=3
    )
    result = predictor.predict(belief, paths, horizon=2)
    risk = result.at(1)
    assert risk.fleet_conflict_probability == 1.0
    assert risk.pair_risks[(0, 1)].conflict_probability == 1.0
    assert risk.pair_risks[(0, 1)].intervention_probability == 1.0
    assert risk.expected_interventions == 1.0


def test_edge_swap_is_recorded_before_safety_filter():
    belief = make_belief(((0, 0), (1, 0)))
    paths = [
        [(0, 0), (1, 0)],
        [(1, 0), (0, 0)],
    ]
    predictor = JointBeliefPredictor(
        np.zeros((4, 4), dtype=bool), deviation_probability=0.0, samples=32
    )
    risk = predictor.predict(belief, paths, horizon=1).at(1)
    assert risk.pair_risks[(0, 1)].conflict_probability == 1.0
    assert risk.expected_interventions >= 1.0


def test_diagonal_crossing_is_recorded():
    belief = make_belief(((0, 0), (1, 0)))
    paths = [
        [(0, 0), (1, 1)],
        [(1, 0), (0, 1)],
    ]
    predictor = JointBeliefPredictor(
        np.zeros((4, 4), dtype=bool), deviation_probability=0.0, samples=32
    )
    risk = predictor.predict(belief, paths, horizon=1).at(1)
    assert risk.pair_risks[(0, 1)].conflict_probability == 1.0


def test_cumulative_trajectory_risk_is_non_decreasing():
    belief = make_belief(((0, 0), (4, 0)))
    paths = [
        [(0, 0), (1, 0), (2, 0)],
        [(4, 0), (3, 0), (2, 0)],
    ]
    predictor = JointBeliefPredictor(
        np.zeros((4, 6), dtype=bool), deviation_probability=0.0, samples=64
    )
    result = predictor.predict(belief, paths, horizon=2)
    assert result.at(1).fleet_conflict_probability == 0.0
    assert result.at(2).fleet_conflict_probability == 1.0
    assert result.at(1).fleet_conflict_probability <= result.at(2).fleet_conflict_probability


def test_risk_graph_and_adaptive_commitment():
    belief = make_belief(((0, 0), (4, 0)))
    paths = [
        [(0, 0), (1, 0), (2, 0)],
        [(4, 0), (3, 0), (2, 0)],
    ]
    predictor = JointBeliefPredictor(
        np.zeros((4, 6), dtype=bool), deviation_probability=0.0, samples=64
    )
    result = predictor.predict(belief, paths, horizon=2)
    graph = build_risk_conflict_graph(
        result.at(2), node_count=2, risk_threshold=0.5
    )
    assert graph.components() == ((0, 1),)
    assert graph.affected_agents == frozenset((0, 1))
    decision = AdaptiveCommitmentController((1, 2), risk_budget=0.1).choose(result)
    assert decision.selected_horizon == 1
    assert decision.feasible_horizons == (1,)
    assert not decision.over_budget


def test_no_feasible_commitment_selects_shortest_and_flags_budget_breach():
    belief = make_belief(((0, 0), (2, 0)))
    paths = [[(0, 0), (1, 0)], [(2, 0), (1, 0)]]
    predictor = JointBeliefPredictor(
        np.zeros((4, 4), dtype=bool), deviation_probability=0.0, samples=32
    )
    result = predictor.predict(belief, paths, horizon=1)
    decision = AdaptiveCommitmentController((1,), risk_budget=0.01).choose(result)
    assert decision.selected_horizon == 1
    assert decision.over_budget


def test_conflict_counts_once_per_pair_step_and_keeps_intervention_units():
    buildings = np.zeros((4, 4), dtype=bool)
    predictor = JointBeliefPredictor(buildings, deviation_probability=0, samples=8)
    # A UAV entering another's hold cell has both vertex and occupied-entry labels.
    paths = (((0, 0), (1, 0), (1, 0)), ((1, 0), (1, 0), (1, 0)))
    result = predictor.predict(make_belief(((0, 0), (1, 0))), paths)
    pair = result.at(2).pair_risks[(0, 1)]
    assert pair.conflict_probability == pair.intervention_probability == 1
    assert pair.expected_conflict_events == result.at(2).expected_conflict_events == 1
    assert pair.mean_first_conflict_step == 1
    assert pair.expected_pair_interventions == result.at(2).expected_interventions == 1

    swap = (((0, 0), (1, 1)), ((1, 1), (0, 0)))
    result = predictor.predict(make_belief(((0, 0), (1, 1))), swap).at(1)
    assert result.expected_conflict_events == 1
    assert result.expected_interventions == 2
    assert result.pair_risks[(0, 1)].expected_pair_interventions == 1


def test_first_conflict_mean_is_conditional_and_union_is_trajectory_level():
    buildings = np.zeros((5, 5), dtype=bool)
    predictor = JointBeliefPredictor(buildings, deviation_probability=0, samples=128)
    starts = ((0, 1), (2, 0), (4, 1))
    paths = (
        ((0, 1), (1, 1), (2, 1), (2, 1)),
        ((2, 0), (2, 0), (2, 1), (2, 1)),
        ((4, 1), (3, 1), (2, 1), (2, 1)),
    )
    result = predictor.predict(make_belief(starts), paths)
    assert result.at(1).fleet_conflict_probability == 0
    assert result.at(1).pair_risks[(0, 1)].mean_first_conflict_step is None
    assert result.at(2).fleet_conflict_probability == 1
    assert result.at(2).expected_conflict_events == 3
    assert result.at(2).expected_interventions == 2
    assert result.at(3).pair_risks[(0, 1)].mean_first_conflict_step == 2


def test_same_seed_short_and_long_rollout_share_random_prefix():
    predictor = JointBeliefPredictor(np.zeros((5, 5), dtype=bool), samples=257, seed=18)
    paths = (((0, 0), (1, 0), (2, 0), (2, 1)), ((4, 0), (3, 0), (2, 0), (2, 1)))
    belief = make_belief(((0, 0), (4, 0)))
    short = predictor.predict(belief, paths, horizon=2)
    long = predictor.predict(belief, paths, horizon=3)
    assert 0 < long.at(2).fleet_conflict_probability < 1
    assert short.at(1) == long.at(1)
    assert short.at(2) == long.at(2)


def test_first_conflict_mean_excludes_trajectories_without_a_conflict():
    early = ((0, 0), (1, 0))
    late = ((0, 0), (4, 0))
    safe = ((0, 0), (4, 4))
    belief = JointBelief(2, (ComponentFactor.from_mapping((0, 1), {
        early: 0.25, late: 0.50, safe: 0.25,
    }),))
    paths = (((0, 0), (1, 0), (2, 0)), ((4, 0), (3, 0), (2, 0)))
    samples, seed = 128, 21
    predictor = JointBeliefPredictor(
        np.zeros((5, 5), dtype=bool), deviation_probability=0, samples=samples, seed=seed
    )
    draws = belief.sample(samples, np.random.default_rng(seed))
    early_count, late_count = draws.count(early), draws.count(late)
    assert 0 < early_count + late_count < samples
    pair = predictor.predict(belief, paths).at(2).pair_risks[(0, 1)]
    assert pair.conflict_probability == (early_count + late_count) / samples
    assert pair.mean_first_conflict_step == (early_count + 2 * late_count) / (early_count + late_count)


def test_zero_threshold_requires_a_positive_event_probability():
    predictor = JointBeliefPredictor(np.zeros((4, 4), dtype=bool), samples=8)
    paths = (((0, 0), (0, 0)), ((3, 3), (3, 3)))
    risk = predictor.predict(make_belief(((0, 0), (3, 3))), paths).at(1)
    graph = build_risk_conflict_graph(risk, node_count=2, risk_threshold=0, intervention_threshold=0)
    assert not graph.edges


def test_overlapping_independent_support_is_rejected_before_sampling():
    with pytest.raises(ValueError, match="overlapping position support"):
        JointBelief(2, (
            ComponentFactor.from_mapping((0,), {((0, 0),): 1, ((3, 3),): 1e-12}),
            ComponentFactor.from_mapping((1,), {((3, 3),): 1}),
        ))
