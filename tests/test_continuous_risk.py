"""Numerical and causal regressions for dynamics-aware prefix prediction."""
import sys
from pathlib import Path

import numpy as np
import pytest

from bpc_rhcr.continuous_risk import (
    ContinuousRiskPredictor, DelayedTelemetry, DynamicsBelief, DynamicsConfig,
    IssuedCommand, integrate_waypoints, reconstruct_dynamics,
    swept_obstacle_hits, swept_pair_squared, advance_grid_particles,
)


def test_pair_sweep_detects_contact_between_separated_endpoints():
    before = np.array([[1., 1.], [2., 1.]])
    after = before[::-1].copy()
    assert np.linalg.norm(before[0] - before[1]) == 1.
    assert np.linalg.norm(after[0] - after[1]) == 1.
    assert swept_pair_squared(before, after)[0] == pytest.approx(0.)


def test_obstacle_sweep_detects_tunnelling_and_preserves_rounded_corner_clearance():
    grid = np.zeros((5, 5), bool)
    grid[2, 2] = True
    # Endpoint-only tests miss the first segment, which crosses the obstacle.
    assert swept_obstacle_hits(np.array([[1., 2.5]]), np.array([[4., 2.5]]), grid, .15)[0]
    # A box expanded independently in x/y would falsely label this a contact.
    corner = np.array([[1.86, 1.86]])
    assert not swept_obstacle_hits(corner, corner, grid, .15)[0]
    tangent = np.array([[1.85, 2.5]])
    assert swept_obstacle_hits(tangent, tangent, grid, .15000001)[0]


def test_explicit_hold_brakes_without_zeroing_velocity():
    grid = np.zeros((8, 8), bool)
    initial = np.array([[2.5, 2.5]])
    result = integrate_waypoints(initial, [[1.8, 0.]], [[2, 2]], [True], grid, return_trace=True)
    assert result.trace[0].positions[0, 0] > initial[0, 0]
    assert result.trace[0].velocities[0, 0] > 0.
    assert max(frame.positions[0, 0] for frame in result.trace) > 2.8
    assert result.acceleration_effort[0] > 0
    # Neither positions nor velocities are modified in place.
    assert initial.tolist() == [[2.5, 2.5]]


def test_explicit_hold_and_filtered_grid_wait_have_distinct_targets():
    grid = np.zeros((8, 8), bool)
    p, v = [[2.9, 2.5]], [[0., 0.]]
    explicit = integrate_waypoints(p, v, [[2, 2]], [True], grid)
    filtered = integrate_waypoints(p, v, [[2, 2]], [False], grid)
    assert explicit.positions[0, 0] == 2.9
    assert filtered.positions[0, 0] < 2.5


def test_swept_boundary_detection_includes_braking_excursion():
    grid = np.zeros((4, 4), bool)
    result = integrate_waypoints([[.2, 2.5]], [[-1.8, 0.]], [[0, 2]], [True], grid, return_trace=True)
    assert result.boundaries[0]
    assert any(frame.boundaries[0] for frame in result.trace)


def test_delayed_reconstruction_matches_causal_deterministic_execution():
    grid = np.zeros((6, 6), bool)
    telemetry = DelayedTelemetry(4, ((1, 1), (4, 4)), ((1.6, 1.5), (4.5, 4.5)), ((.2, 0.), (0., 0.)))
    command = IssuedCommand(4, ((2, 1), (4, 3)), (False, True))
    belief = reconstruct_dynamics(grid, telemetry, [command], 5, samples=7, deviation_probability=0.)
    actual = integrate_waypoints(telemetry.positions, telemetry.velocities, [[2, 1], [4, 4]], command.holds, grid)
    assert belief.telemetry_age == 1
    np.testing.assert_allclose(belief.positions, np.repeat(actual.positions[None], 7, axis=0))
    np.testing.assert_allclose(belief.velocities, np.repeat(actual.velocities[None], 7, axis=0))
    assert np.all(belief.grid_positions[:, 0] == (2, 1))
    assert np.all(belief.grid_positions[:, 1] == (4, 4))


def test_reconstruction_rejects_future_telemetry_commands_and_missing_history():
    grid = np.zeros((5, 5), bool)
    telemetry = DelayedTelemetry(4, ((1, 1),), ((1.5, 1.5),), ((0., 0.),))
    current = IssuedCommand(5, ((2, 1),), (False,))
    with pytest.raises(ValueError, match="capture"):
        reconstruct_dynamics(grid, telemetry, [], 3)
    with pytest.raises(ValueError, match="future"):
        reconstruct_dynamics(grid, telemetry, [current], 5)
    with pytest.raises(ValueError, match="complete"):
        reconstruct_dynamics(grid, telemetry, [], 5)
    old = IssuedCommand(3, ((1, 1),), (False,))
    valid = IssuedCommand(4, ((2, 1),), (False,))
    # Commands before the delivered observation do not alter reconstructed state.
    one = reconstruct_dynamics(grid, telemetry, [valid], 5, samples=16, seed=5)
    two = reconstruct_dynamics(grid, telemetry, [old, valid], 5, samples=16, seed=5)
    np.testing.assert_array_equal(one.positions, two.positions)


def test_prediction_preserves_shared_random_prefix_and_monotone_union_risks():
    grid = np.zeros((8, 8), bool)
    telemetry = DelayedTelemetry(0, ((1, 1), (3, 1)), ((1.5, 1.5), (3.5, 1.5)), ((1.2, 0.), (-1.2, 0.)))
    belief = reconstruct_dynamics(grid, telemetry, [], 0, samples=24, seed=17)
    predictor = ContinuousRiskPredictor(grid, belief, ((4, 1), (0, 1)), seed=18)
    paths = (((1, 1), (2, 1), (3, 1), (4, 1)), ((3, 1), (2, 1), (1, 1), (0, 1)))
    short, long = predictor.evaluate(paths, horizon=1), predictor.evaluate(paths, horizon=3)
    assert short.at(1) == long.at(1)
    assert predictor.evaluate(paths, horizon=3) is long
    assert predictor.evaluations == 2
    for name in ("discrete_conflict_probability", "contact_probability", "close_probability",
                 "obstacle_probability", "boundary_probability", "unsafe_probability"):
        values = [getattr(long.at(h), name) for h in (1, 2, 3)]
        assert values == sorted(values)
    assert long.at(3).expected_progress == pytest.approx(sum(long.at(3).per_agent_progress))


def test_dynamics_can_find_contact_even_when_discrete_cells_and_commands_hold():
    grid = np.zeros((6, 6), bool)
    telemetry = DelayedTelemetry(0, ((1, 1), (2, 1)), ((1.5, 1.5), (2.5, 1.5)), ((1.8, 0.), (-1.8, 0.)))
    belief = reconstruct_dynamics(grid, telemetry, [], 0, samples=4)
    model = ContinuousRiskPredictor(grid, belief, ((1, 1), (2, 1)), deviation_probability=0.)
    forecast = model.evaluate((((1, 1), (1, 1)), ((2, 1), (2, 1)))).at(1)
    assert forecast.discrete_conflict_probability == 0
    assert forecast.contact_probability == 1
    assert forecast.unsafe_probability == 1
    assert forecast.pair_risks == {(0, 1): 1.}
    assert forecast.agent_risk == (1., 1.)


def test_vectorized_actuator_matches_upstream_double_integrator():
    simulator = Path(__file__).resolve().parents[2] / "RCSR-RHCR/experiments/simulator/src"
    if simulator.exists():
        sys.path.insert(0, str(simulator))
    upstream = pytest.importorskip("urban_lifelong_planning.continuous_dynamics")
    upstream_config = upstream.ContinuousConfig()
    grid = np.zeros((10, 10), bool)
    positions = np.array([[2.1, 2.6], [5.5, 5.5]])
    velocities = np.array([[.8, -.2], [-.9, .5]])
    endpoints, holds = np.array([[3, 3], [5, 5]]), (False, True)
    expected = [upstream.DoubleIntegrator(tuple(p), tuple(v), upstream_config) for p, v in zip(positions, velocities)]
    targets = [agent.pos if held else upstream.grid_to_continuous(*point) for agent, held, point in zip(expected, holds, endpoints)]
    control = upstream.PDController(upstream_config)
    for _ in range(upstream_config.substeps_per_planning_step):
        for agent, target in zip(expected, targets):
            agent.step(control.control(agent.pos, agent.vel, target))
    result = integrate_waypoints(positions, velocities, endpoints, holds, grid)
    np.testing.assert_allclose(result.positions, [agent.pos for agent in expected], atol=1e-12)
    np.testing.assert_allclose(result.velocities, [agent.vel for agent in expected], atol=1e-12)


def test_belief_and_telemetry_do_not_alias_mutable_inputs():
    initial = np.array([[[1.5, 1.5]]])
    belief = DynamicsBelief(np.array([[[1, 1]]]), initial, np.zeros_like(initial), 0, 0)
    initial[:] = 100.
    assert belief.positions[0, 0, 0] == 1.5
    with pytest.raises(ValueError):
        belief.positions[0, 0, 0] = 100.


def test_accelerated_integrator_matches_reference_geometry_and_dynamics():
    pytest.importorskip("numba")
    rng = np.random.default_rng(8841)
    grid = rng.random((12, 12)) < .22
    positions = rng.uniform(.1, 11.9, (9, 6, 2))
    velocities = rng.uniform(-1.8, 1.8, positions.shape)
    targets = rng.integers(0, 12, positions.shape)
    holds = rng.random((9, 6)) < .3
    slow = integrate_waypoints(positions, velocities, targets, holds, grid, use_acceleration=False)
    fast = integrate_waypoints(positions, velocities, targets, holds, grid, use_acceleration=True)
    for name in ("positions", "velocities", "acceleration_effort", "minimum_pair_distance"):
        np.testing.assert_allclose(getattr(slow, name), getattr(fast, name), atol=1e-12)
    for name in ("pair_contacts", "pair_close", "obstacles", "boundaries"):
        np.testing.assert_array_equal(getattr(slow, name), getattr(fast, name))


def test_accelerated_grid_particles_match_audited_filter_on_dense_random_cases():
    pytest.importorskip("numba")
    rng = np.random.default_rng(901)
    grid = rng.random((9, 9)) < .2
    grid[2:4, 2:4] = False
    legal = np.argwhere(~grid)[:, ::-1]
    # Dense, correlated states plus random references exercise start occupancy,
    # diagonal crossings, duplicate destinations, legal-corner checks and ties.
    states = np.stack([legal[rng.choice(len(legal), 18, replace=False)] for _ in range(40)])
    for probability in (0., .25, 1.):
        for _ in range(4):
            refs = legal[rng.choice(len(legal), 18)]
            holds = rng.random(18) < .2
            draws = rng.random((40, 18))
            slow = advance_grid_particles(grid, states, refs, holds, draws, probability, use_acceleration=False)
            fast = advance_grid_particles(grid, states, refs, holds, draws, probability, use_acceleration=True)
            for left, right in zip(slow, fast):
                np.testing.assert_array_equal(left, right)
            states = fast[0]
