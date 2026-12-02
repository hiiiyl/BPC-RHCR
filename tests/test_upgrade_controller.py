"""Behavioural integration tests for the reusable dynamics-aware controller."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pytest

from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor
from bpc_rhcr.continuous_risk import DelayedTelemetry, IssuedCommand, integrate_waypoints
from bpc_rhcr.dynamics_controller import DynamicsAwareBPCController, DynamicsAwareConfig
from bpc_rhcr.motion import validate_joint_paths
from bpc_rhcr.progress_repair import ProgressRepairConfig


def belief_at(starts):
    return JointBelief(len(starts), (
        ComponentFactor.from_mapping(range(len(starts)), {tuple(starts): 1.}),))


def controller(grid, *, physical=True, evaluations=9):
    predictor = JointBeliefPredictor(grid, deviation_probability=0., samples=1, seed=17)
    config = DynamicsAwareConfig(
        repair=ProgressRepairConfig(max_evaluations=evaluations, max_rounds=1),
        dynamics_samples=1, progress_samples=1,
        use_continuous_risk=physical, use_a5_seed=False,
    )
    return DynamicsAwareBPCController(predictor, config)


def test_controller_repairs_inertial_obstacle_contact_without_losing_multistep_progress():
    grid = np.zeros((8, 8), bool)
    grid[2, 2] = True
    starts, goals = ((1, 1),), ((5, 1),)
    paths = (((1, 1), (2, 1), (3, 1), (4, 1), (5, 1)),)
    # The nominal grid path is legal, but upward momentum clips the building
    # corner while the physical UAV turns toward its first eastern waypoint.
    telemetry = DelayedTelemetry(0, starts, ((1.5, 1.6),), ((0., 1.2),))
    result = controller(grid).refine_paths(
        paths=paths, starts=starts, goals=goals, belief=belief_at(starts),
        telemetry=telemetry, assigned={0},
    )
    assert result.repair.before_scores[1].discrete_risk == 0.
    assert result.repair.before_scores[1].continuous_risk == 1.
    assert result.repair.accepted
    assert result.feasible
    assert result.continuous_forecast.at(result.selected_horizon).obstacle_probability == 0.
    assert result.repair.after_scores[4].progress == pytest.approx(4.)
    assert result.paths[0][-1] == goals[0]
    assert result.paths != paths
    assert validate_joint_paths(grid, result.paths, starts)
    assert result.repair.evaluations <= 9


def test_explicit_rhcr_hold_fallback_reports_inertial_contact_infeasibility():
    grid = np.zeros((6, 6), bool)
    starts = ((1, 1), (2, 1))
    paths = tuple((point,) * 5 for point in starts)
    telemetry = DelayedTelemetry(0, starts, ((1.5, 1.5), (2.5, 1.5)),
                                 ((1.8, 0.), (-1.8, 0.)))
    result = controller(grid).refine_paths(
        paths=paths, starts=starts, goals=starts, belief=belief_at(starts),
        telemetry=telemetry, planner_fallback=True,
    )
    assert result.rhcr_fallback
    assert result.paths == paths
    assert result.selected_horizon == 1
    assert result.issued_holds == ((True, True),)
    assert result.discrete_risks[1] == 0.
    assert result.continuous_forecast.at(1).contact_probability == 1.
    assert not result.feasible
    assert result.diagnostics["fallback_reason"] == "no_evaluated_prefix_meets_both_budgets"


def test_safe_issued_recovery_can_override_more_than_one_step_of_progress_loss():
    grid = np.zeros((9, 9), bool)
    starts = ((1, 1), (3, 1))
    paths = (((1, 1), (2, 2), (3, 3), (4, 4), (5, 5)),
             ((3, 1), (2, 0), (1, 0), (0, 0), (0, 0)))
    goals = tuple(path[-1] for path in paths)
    # Legal grid paths cross physically because the actuators have tracking
    # offsets. Holding one UAV removes the immediate contact but costs more
    # than the ordinary repair allowance of one unit of four-step progress.
    telemetry = DelayedTelemetry(0, starts, ((2.25, .5), (2.75, 2.5)),
                                 ((0., 0.), (0., 0.)))
    result = controller(grid).refine_paths(
        paths=paths, starts=starts, goals=goals, belief=belief_at(starts), telemetry=telemetry)
    assert result.repair.before_scores[1].continuous_risk == 1.
    assert result.feasible
    assert result.selected_horizon == 1
    assert result.issued_holds == ((True, False),)
    assert result.continuous_forecast.at(1).contact_probability == 0.
    assert result.continuous_forecast.at(1).unsafe_probability == 0.
    lost_progress = result.repair.before_scores[4].progress - result.repair.after_scores[4].progress
    assert lost_progress > 1.
    assert result.repair.reasons["safety_recovery_progress_override"] == 1
    # Later forecasts stay visible, and the risky unissued suffix is excluded
    # from this commitment. The controller has to replan after the safe step.
    assert result.continuous_forecast.at(4).contact_probability == 1.
    assert len(result.command_references()) == len(result.issued_holds) == 1


def test_physical_mode_requires_telemetry_while_discrete_ablation_does_not():
    grid = np.zeros((6, 6), bool)
    starts, goals = ((1, 1),), ((4, 1),)
    paths = (((1, 1), (2, 1), (3, 1), (4, 1), (4, 1)),)
    kwargs = dict(paths=paths, starts=starts, goals=goals, belief=belief_at(starts))
    with pytest.raises(ValueError, match="telemetry"):
        controller(grid).refine_paths(**kwargs)
    ablation = controller(grid, physical=False).refine_paths(**kwargs)
    assert ablation.feasible
    assert ablation.continuous_forecast is None
    assert ablation.diagnostics["dynamics_samples"] == 0


def test_controller_rejects_future_commands_and_missing_delayed_history():
    grid = np.zeros((6, 6), bool)
    starts, goals = ((1, 1),), ((4, 1),)
    paths = (((1, 1), (2, 1), (3, 1), (4, 1), (4, 1)),)
    telemetry = DelayedTelemetry(0, starts, ((1.5, 1.5),), ((0., 0.),))
    kwargs = dict(paths=paths, starts=starts, goals=goals, belief=belief_at(starts),
                  telemetry=telemetry, now=1)
    policy = controller(grid)
    with pytest.raises(ValueError, match="complete"):
        policy.refine_paths(**kwargs)
    with pytest.raises(ValueError, match="future"):
        policy.refine_paths(**kwargs, commands=(IssuedCommand(1, ((2, 1),), (False,)),))
    accepted = policy.refine_paths(**kwargs, commands=(IssuedCommand(0, ((2, 1),), (False,)),))
    assert accepted.diagnostics["telemetry_age"] == 1


def test_nonconfigured_window_length_uses_only_fitting_commitments():
    grid = np.zeros((6, 6), bool)
    starts, goals = ((1, 1),), ((4, 1),)
    # Three transitions fit neither the 4-step commitment nor a 4-row hold mask.
    paths = (((1, 1), (2, 1), (3, 1), (4, 1)),)
    telemetry = DelayedTelemetry(0, starts, ((1.5, 1.5),), ((0., 0.),))
    result = controller(grid, evaluations=1).refine_paths(
        paths=paths, starts=starts, goals=goals, belief=belief_at(starts), telemetry=telemetry)
    assert result.selected_horizon in (1, 2)
    assert len(result.issued_holds) == result.selected_horizon
    assert set(result.discrete_risks) == {1, 2}


def test_public_plan_cycle_runs_with_real_rhcr_and_returns_exact_executable_commands():
    location = os.environ.get("RCSR_REPO_ROOT")
    if not location:
        pytest.skip("set RCSR_REPO_ROOT to run the public RHCR integration")
    sys.path.insert(0, str(Path(location).resolve() / "experiments/simulator" / "src"))
    from urban_lifelong_planning.rhcr_adapted import RHCRAdapted, RHCRConfig

    grid = np.zeros((9, 9), bool)
    starts, goals = ((1, 1), (7, 7)), ((4, 1), (7, 4))
    positions = np.array(starts, float) + .5
    telemetry = DelayedTelemetry(0, starts, positions, np.zeros_like(positions))
    planner = RHCRAdapted(RHCRConfig(planning_window=4, execution_horizon=2), goal_radius=0.)
    result = controller(grid, evaluations=1).plan_cycle(
        buildings=grid, starts=starts, goals=goals, belief=belief_at(starts),
        rhcr_planner=planner, telemetry=telemetry, assigned={0, 1},
    )
    assert result.feasible
    assert validate_joint_paths(grid, result.paths, starts)
    references = result.command_references()
    assert len(references) == len(result.issued_holds) == result.selected_horizon
    assert references == tuple(tuple(path[j] for path in result.paths)
                               for j in range(1, result.selected_horizon + 1))
    p, v = positions, np.zeros_like(positions)
    for reference, holds in zip(references, result.issued_holds):
        physical = integrate_waypoints(p, v, reference, holds, grid)
        assert not physical.pair_close.any()
        assert not physical.obstacles.any()
        assert not physical.boundaries.any()
        p, v = physical.positions, physical.velocities
