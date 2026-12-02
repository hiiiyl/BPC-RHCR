import numpy as np
import pytest

from bpc_rhcr.continuous_risk import ContinuousRiskPredictor, DynamicsBelief, integrate_waypoints


def test_swept_obstacle_contact_at_clipped_lower_edge_is_preserved():
    grid = np.zeros((4, 4), bool)
    grid[0, 1] = True
    points = np.array([[[2.15, .5]]])
    assert abs(points[0, 0, 0] - 2) < .15
    for accelerated in (False, True):
        actual = integrate_waypoints(points, np.zeros_like(points), [[[2, 0]]], [[True]], grid,
                                     use_acceleration=accelerated, collect_minimum=False)
        assert actual.obstacles.item()


def test_search_prefix_cache_matches_fresh_rollout_after_a_branch():
    grid = np.zeros((6, 6), bool)
    starts = np.array([[[0, 0], [2, 0]], [[0, 1], [2, 0]]])
    dynamics = DynamicsBelief(starts, starts + .5, np.zeros_like(starts, dtype=float), 0, 0)
    a = (((0, 0), (1, 0), (2, 0)), ((2, 0), (2, 1), (1, 1)))
    b = (((0, 0), (1, 0), (0, 0)), ((2, 0), (2, 1), (3, 1)))
    goals = ((3, 0), (0, 2))
    model = ContinuousRiskPredictor(grid, dynamics, goals, seed=18)
    model.evaluate(a)
    assert model.evaluate(b) == ContinuousRiskPredictor(grid, dynamics, goals, seed=18).evaluate(b)
    assert model.evaluate(a, horizon=1).at(1) == model.evaluate(a).at(1)


def test_posterior_allocator_uses_current_belief_over_stale_delivered_point():
    pytest.importorskip("urban_lifelong_planning")
    from bpc_rhcr.integrations.posterior_allocator import PosteriorServiceAllocator

    grid = np.zeros((8, 8), bool)
    allocator = PosteriorServiceAllocator(({(6, 0): .9, (0, 0): .1}, {(0, 0): 1.}), 1.)
    proposed = allocator.allocate(grid, [(0, 0), (6, 0)], [0, 1], {0: (0, 0), 1: (7, 0)})
    assert sorted(proposed) == [(0, 1), (1, 0)]
