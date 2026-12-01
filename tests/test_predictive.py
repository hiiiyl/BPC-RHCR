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
