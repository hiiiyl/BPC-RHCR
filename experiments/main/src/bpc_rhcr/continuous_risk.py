"""Causal position/velocity particles and swept continuous-prefix prediction.

The physical belief deliberately remains separate from RCSR's task-conditioned
grid belief.  It requires a timestamped position/velocity observation and only
commands issued after that observation.  Grid centres alone do not determine
velocity.  Risk values are finite-particle estimates, not safety certificates.

The actuator contract matches the formal replay: the ordered discrete filter's
accepted endpoint becomes the waypoint; an explicit hold fixes the waypoint at
the physical position at the beginning of that planning step.  Holding still
requires braking, and does not reset velocity.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isclose, isfinite
from typing import Mapping, Sequence

import numpy as np

from .motion import legal_cell, legal_transition, reference_projection, resolve_joint_moves
from .types import AgentPair, Point, as_point
from .continuous_risk_fast import (
    AVAILABLE as _FAST_AVAILABLE, integrate_batch as _integrate_batch,
    advance_grid_batch as _advance_grid_batch,
)


@dataclass(frozen=True)
class DynamicsConfig:
    cell_size: float = 1.0
    control_dt: float = .05
    planning_step_duration: float = 1.0
    substeps_per_planning_step: int = 20
    v_max: float = 1.8
    a_max: float = 3.0
    robot_radius: float = .15
    Kp: float = 8.0
    Kd: float = 2.5
    close_distance: float = .60

    def __post_init__(self):
        positive = (self.cell_size, self.control_dt, self.planning_step_duration,
                    self.v_max, self.a_max, self.robot_radius, self.Kp, self.Kd,
                    self.close_distance)
        if any(not isfinite(x) or x <= 0 for x in positive):
            raise ValueError("dynamics parameters must be finite and positive")
        n = self.substeps_per_planning_step
        if int(n) != n or n < 1 or not isclose(n * self.control_dt, self.planning_step_duration):
            raise ValueError("control substeps must cover exactly one planning step")
        if self.close_distance < 2 * self.robot_radius:
            raise ValueError("close distance must include the contact distance")


def _array(value, dtype, dimensions, name):
    result = np.asarray(value, dtype=dtype).copy()
    if result.ndim != dimensions or result.shape[-1] != 2 or not np.isfinite(result).all():
        raise ValueError(f"{name} must have shape (..., UAVs, 2) and finite values")
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class DelayedTelemetry:
    capture_step: int
    grid_positions: Sequence[Point]
    positions: Sequence[Sequence[float]]
    velocities: Sequence[Sequence[float]]

    def __post_init__(self):
        if self.capture_step < 0 or int(self.capture_step) != self.capture_step:
            raise ValueError("capture_step must be a nonnegative integer")
        grid = tuple(as_point(p) for p in self.grid_positions)
        if not grid or len(set(grid)) != len(grid):
            raise ValueError("telemetry requires distinct occupied grid cells")
        positions = _array(self.positions, float, 2, "positions")
        velocities = _array(self.velocities, float, 2, "velocities")
        if positions.shape != velocities.shape or len(grid) != len(positions):
            raise ValueError("telemetry arrays must have the same UAV count")
        object.__setattr__(self, "grid_positions", grid)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "velocities", velocities)


@dataclass(frozen=True)
class IssuedCommand:
    step: int
    references: Sequence[Point]
    holds: Sequence[bool]

    def __post_init__(self):
        if self.step < 0 or int(self.step) != self.step:
            raise ValueError("command step must be a nonnegative integer")
        refs = tuple(as_point(p) for p in self.references)
        holds = tuple(bool(x) for x in self.holds)
        if not refs or len(refs) != len(holds):
            raise ValueError("commands need one reference and hold flag per UAV")
        object.__setattr__(self, "references", refs)
        object.__setattr__(self, "holds", holds)


@dataclass(frozen=True)
class DynamicsBelief:
    grid_positions: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    current_step: int
    telemetry_step: int

    def __post_init__(self):
        raw_grid = np.asarray(self.grid_positions)
        if not np.isfinite(raw_grid).all() or not np.equal(raw_grid, np.floor(raw_grid)).all():
            raise ValueError("particle grid coordinates must be integers")
        grid = _array(raw_grid, np.int64, 3, "grid_positions")
        positions = _array(self.positions, float, 3, "positions")
        velocities = _array(self.velocities, float, 3, "velocities")
        if grid.shape != positions.shape or grid.shape != velocities.shape or not grid.shape[0] or not grid.shape[1]:
            raise ValueError("particle arrays must have equal nonempty shapes")
        if not 0 <= self.telemetry_step <= self.current_step:
            raise ValueError("telemetry cannot come from the future")
        if any(len({tuple(p) for p in row}) != len(row) for row in grid):
            raise ValueError("particle grid states cannot have duplicate occupants")
        object.__setattr__(self, "grid_positions", grid)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "velocities", velocities)

    @property
    def samples(self):
        return self.positions.shape[0]

    @property
    def agent_count(self):
        return self.positions.shape[1]

    @property
    def telemetry_age(self):
        return self.current_step - self.telemetry_step


def swept_pair_squared(starts, ends):
    """Closest pair separation along synchronous straight substep segments."""
    starts, ends = np.asarray(starts, float), np.asarray(ends, float)
    left, right = np.triu_indices(starts.shape[-2], 1)
    separation = starts[..., left, :] - starts[..., right, :]
    delta = ends[..., left, :] - ends[..., right, :] - separation
    denom = np.sum(delta * delta, axis=-1)
    fraction = np.clip(np.divide(-np.sum(separation * delta, axis=-1), denom,
                                out=np.zeros_like(denom), where=denom > 0), 0, 1)
    closest = separation + fraction[..., None] * delta
    return np.sum(closest * closest, axis=-1)


def _segment_rectangle_squared(starts, ends, lower, upper):
    """Exact distance from line segments to axis-aligned closed rectangles."""
    delta = ends - starts
    endpoint_a = np.maximum(np.maximum(lower - starts, starts - upper), 0)
    endpoint_b = np.maximum(np.maximum(lower - ends, ends - upper), 0)
    answer = np.minimum(np.sum(endpoint_a**2, axis=-1), np.sum(endpoint_b**2, axis=-1))
    length_sq = np.sum(delta * delta, axis=-1)
    for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
        corner = np.stack((upper[..., 0] if x else lower[..., 0],
                           upper[..., 1] if y else lower[..., 1]), axis=-1)
        fraction = np.clip(np.divide(np.sum((corner - starts) * delta, axis=-1), length_sq,
                                    out=np.zeros_like(length_sq), where=length_sq > 0), 0, 1)
        answer = np.minimum(answer, np.sum((starts + fraction[..., None] * delta - corner)**2, axis=-1))
    # Segment/rectangle intersection (slab method), including stationary axes.
    enter, leave = np.zeros_like(answer), np.ones_like(answer)
    intersects = np.ones_like(answer, dtype=bool)
    for axis in (0, 1):
        moving = np.abs(delta[..., axis]) > 1e-15
        one = np.divide(lower[..., axis] - starts[..., axis], delta[..., axis],
                        out=np.zeros_like(answer), where=moving)
        two = np.divide(upper[..., axis] - starts[..., axis], delta[..., axis],
                        out=np.zeros_like(answer), where=moving)
        enter = np.maximum(enter, np.where(moving, np.minimum(one, two), -np.inf))
        leave = np.minimum(leave, np.where(moving, np.maximum(one, two), np.inf))
        intersects &= moving | ((starts[..., axis] >= lower[..., axis]) & (starts[..., axis] <= upper[..., axis]))
    return np.where(intersects & (enter <= leave), 0., answer)


def swept_obstacle_hits(starts, ends, buildings, radius, cell_size=1.):
    """Disk sweep against occupied cells, including rounded rectangle corners."""
    starts, ends = np.asarray(starts, float), np.asarray(ends, float)
    grid = np.asarray(buildings, bool)
    result = np.zeros(starts.shape[:-1], dtype=bool)
    lower_cell = (np.ceil((np.minimum(starts, ends) - radius) / cell_size) - 1).astype(int)
    upper_cell = np.floor((np.maximum(starts, ends) + radius) / cell_size).astype(int)
    spans = np.max((upper_cell - lower_cell).reshape(-1, 2), axis=0)
    for dx in range(int(spans[0]) + 1):
        for dy in range(int(spans[1]) + 1):
            cells = lower_cell + (dx, dy)
            x, y = cells[..., 0], cells[..., 1]
            valid = ((x >= 0) & (x < grid.shape[1]) & (y >= 0) & (y < grid.shape[0])
                     & (x <= upper_cell[..., 0]) & (y <= upper_cell[..., 1]) & ~result)
            occupied = valid & grid[np.clip(y, 0, grid.shape[0] - 1), np.clip(x, 0, grid.shape[1] - 1)]
            if not np.any(occupied):
                continue
            low = cells[occupied] * cell_size
            result[occupied] |= _segment_rectangle_squared(starts[occupied], ends[occupied], low, low + cell_size) <= radius**2
    return result


@dataclass(frozen=True)
class DynamicsTrace:
    positions: np.ndarray
    velocities: np.ndarray
    pair_contacts: np.ndarray
    pair_close: np.ndarray
    obstacles: np.ndarray
    boundaries: np.ndarray


@dataclass(frozen=True)
class DynamicsStep:
    positions: np.ndarray
    velocities: np.ndarray
    pair_contacts: np.ndarray
    pair_close: np.ndarray
    obstacles: np.ndarray
    boundaries: np.ndarray
    acceleration_effort: np.ndarray
    minimum_pair_distance: np.ndarray
    trace: tuple[DynamicsTrace, ...] = ()


def integrate_waypoints(positions, velocities, grid_targets, holds, buildings,
                        config=None, *, return_trace=False, collect_risk=True, use_acceleration=True, collect_minimum=True):
    """Vectorized upstream PD/semi-implicit-Euler step, with swept geometry.

    Inputs have shape ``(..., UAVs, 2)``; holds broadcast to ``(..., UAVs)``.
    Pair columns follow ``np.triu_indices(UAVs, 1)``.  Explicit holds preserve
    inertia and fix a physical waypoint once, not at each control substep.
    """
    cfg = config or DynamicsConfig()
    p, v = np.asarray(positions, float).copy(), np.asarray(velocities, float).copy()
    if p.shape != v.shape or p.ndim < 2 or p.shape[-1] != 2 or not np.isfinite(p).all() or not np.isfinite(v).all():
        raise ValueError("positions and velocities must be finite arrays of the same shape")
    targets = (np.asarray(grid_targets, float) + .5) * cfg.cell_size
    targets = np.where(np.asarray(holds, bool)[..., None], p, targets)
    left, right = np.triu_indices(p.shape[-2], 1)
    pair_shape = p.shape[:-2] + (len(left),)
    if _FAST_AVAILABLE and use_acceleration and not return_trace:
        physical_shape, agent_shape = p.shape, p.shape[:-1]
        n = p.shape[-2]
        values = _integrate_batch(
            np.ascontiguousarray(p.reshape(-1, n, 2)), np.ascontiguousarray(v.reshape(-1, n, 2)),
            np.ascontiguousarray(np.broadcast_to(targets, p.shape).reshape(-1, n, 2)),
            np.asarray(buildings, bool), cfg.cell_size, cfg.control_dt, cfg.substeps_per_planning_step,
            cfg.v_max, cfg.a_max, cfg.robot_radius, cfg.Kp, cfg.Kd, cfg.close_distance, collect_risk, collect_minimum)
        return DynamicsStep(values[0].reshape(physical_shape), values[1].reshape(physical_shape),
                            values[2].reshape(pair_shape), values[3].reshape(pair_shape),
                            values[4].reshape(agent_shape), values[5].reshape(agent_shape),
                            values[6].reshape(agent_shape), values[7].reshape(pair_shape))
    contacts, close = np.zeros(pair_shape, bool), np.zeros(pair_shape, bool)
    obstacles, boundaries = np.zeros(p.shape[:-1], bool), np.zeros(p.shape[:-1], bool)
    effort, minimum = np.zeros(p.shape[:-1]), np.full(pair_shape, np.inf)
    traces = []
    upper = np.array([buildings.shape[1], buildings.shape[0]]) * cfg.cell_size - cfg.robot_radius
    for _ in range(cfg.substeps_per_planning_step):
        before = p.copy()
        acceleration = cfg.Kp * (targets - p) - cfg.Kd * v
        norm = np.linalg.norm(acceleration, axis=-1, keepdims=True)
        acceleration *= np.minimum(1., np.divide(cfg.a_max, norm, out=np.ones_like(norm), where=norm > 0))
        effort += np.sum(acceleration**2, axis=-1) * cfg.control_dt
        v += acceleration * cfg.control_dt
        speed = np.linalg.norm(v, axis=-1, keepdims=True)
        v *= np.minimum(1., np.divide(cfg.v_max, speed, out=np.ones_like(speed), where=speed > 0))
        p += v * cfg.control_dt
        if collect_risk or return_trace:
            squared = swept_pair_squared(before, p)
            hit, proximity = squared <= (2 * cfg.robot_radius)**2, (squared < cfg.close_distance**2) | (squared <= (2 * cfg.robot_radius)**2)
            obstruction = swept_obstacle_hits(before, p, buildings, cfg.robot_radius, cfg.cell_size)
            outside = ((np.minimum(before, p) < cfg.robot_radius) | (np.maximum(before, p) > upper)).any(axis=-1)
            contacts |= hit
            close |= proximity
            obstacles |= obstruction
            boundaries |= outside
            if collect_minimum:
                minimum = np.minimum(minimum, np.sqrt(squared))
            if return_trace:
                traces.append(DynamicsTrace(p.copy(), v.copy(), hit, proximity, obstruction, outside))
    return DynamicsStep(p, v, contacts, close, obstacles, boundaries, effort, minimum, tuple(traces))


def advance_grid_particles(buildings, states, refs, holds, draws,
                           deviation_probability, project=None, *, use_acceleration=True):
    """Advance joint grid particles through the audited discrete executor.

    ``draws`` is explicitly supplied, with shape (particles, UAVs); no RNG is
    consumed here. Returns accepted states, fleet conflict flags and per-agent
    filter-intervention flags. Both implementations use the identical tracker,
    tie breaking and ordered filter. Inputs must already be legal joint states.
    """
    states = np.asarray(states, np.int64)
    refs = tuple(as_point(p) for p in refs)
    draws = np.asarray(draws, float)
    holds = tuple(bool(x) for x in holds)
    if states.ndim != 3 or states.shape[2] != 2 or states.shape[1] != len(refs):
        raise ValueError("states must have shape (particles, UAVs, 2)")
    if len(holds) != len(refs) or draws.shape != states.shape[:2]:
        raise ValueError("draws and holds must match the particle fleet")
    if _FAST_AVAILABLE and use_acceleration:
        return _advance_grid_batch(np.asarray(buildings, bool), states,
                                   np.asarray(refs, np.int64), np.asarray(holds, bool),
                                   draws, float(deviation_probability))
    if project is None:
        project = lru_cache(maxsize=32768)(lambda p, r: reference_projection(buildings, p, r))
    accepted = np.empty_like(states)
    conflicts = np.zeros(len(states), bool)
    interventions = np.zeros((len(states), len(refs)), bool)
    for row, state in enumerate(states):
        starts = tuple(tuple(int(x) for x in p) for p in state)
        proposals = tuple(p if held or draw < deviation_probability else project(p, ref)
                          for p, ref, held, draw in zip(starts, refs, holds, draws[row]))
        outcome = resolve_joint_moves(buildings, starts, proposals, 1)
        accepted[row] = outcome.positions
        conflicts[row] = any(event.kind != "safety_filter_intervention" for event in outcome.events)
        for agent in outcome.intervention_agents:
            interventions[row, agent] = True
    return accepted, conflicts, interventions


# Internal spelling retained for callers within the physical observer.
_advance_grid = advance_grid_particles


def _validate_randomness(samples, probability, seed):
    if samples < 1 or int(samples) != samples or seed < 0 or int(seed) != seed:
        raise ValueError("samples must be positive and seed must be nonnegative integers")
    if not isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("deviation_probability must lie in [0, 1]")


def reconstruct_dynamics(buildings, telemetry: DelayedTelemetry,
                         commands: Sequence[IssuedCommand], now: int, *, samples=32,
                         deviation_probability=.25, seed=9173, config=None):
    """Propagate delayed telemetry using only a contiguous issued-command log.

    Commands before the anchor are ignored. Future/current-step commands,
    duplicate timestamps and gaps are rejected.  No observed future grid state
    or random tape is accepted by this API.
    """
    _validate_randomness(samples, deviation_probability, seed)
    samples = int(samples)
    if int(now) != now or now < telemetry.capture_step:
        raise ValueError("now must be at or after the telemetry capture step")
    if any(command.step >= now for command in commands):
        raise ValueError("command log contains a current or future command")
    recent = [c for c in commands if c.step >= telemetry.capture_step]
    if [c.step for c in recent] != list(range(telemetry.capture_step, now)):
        raise ValueError("command log must be ordered, complete and duplicate-free since telemetry")
    graph = np.asarray(buildings, bool).copy()
    if graph.ndim != 2 or not graph.size:
        raise ValueError("buildings must be a nonempty two-dimensional map")
    graph.flags.writeable = False
    if any(not legal_cell(graph, p) for p in telemetry.grid_positions):
        raise ValueError("telemetry contains a blocked or out-of-map occupied cell")
    n = len(telemetry.grid_positions)
    if any(len(c.references) != n for c in recent):
        raise ValueError("command fleet size differs from telemetry")
    states = np.repeat(np.asarray(telemetry.grid_positions, int)[None, ...], samples, axis=0)
    positions = np.repeat(telemetry.positions[None, ...], samples, axis=0)
    velocities = np.repeat(telemetry.velocities[None, ...], samples, axis=0)
    rng = np.random.default_rng(seed)
    project = lru_cache(maxsize=32768)(lambda p, r: reference_projection(graph, p, r))
    for command in recent:
        states, _, _ = _advance_grid(graph, states, command.references, command.holds,
                                    rng.random((samples, n)), deviation_probability, project)
        physical = integrate_waypoints(positions, velocities, states, command.holds, graph, config, collect_risk=False)
        positions, velocities = physical.positions, physical.velocities
    return DynamicsBelief(states, positions, velocities, int(now), telemetry.capture_step)


@dataclass(frozen=True)
class ContinuousHorizonRisk:
    horizon: int
    discrete_conflict_probability: float
    contact_probability: float
    close_probability: float
    near_probability: float
    obstacle_probability: float
    boundary_probability: float
    unsafe_probability: float
    expected_progress: float
    per_agent_progress: tuple[float, ...]
    expected_waits: float
    expected_interventions: float
    smoothness: float
    agent_risk: tuple[float, ...]
    pair_risks: Mapping[AgentPair, float]


@dataclass(frozen=True)
class ContinuousForecast:
    horizons: Mapping[int, ContinuousHorizonRisk]
    samples: int
    seed: int
    telemetry_age: int

    def at(self, horizon):
        try:
            return self.horizons[horizon]
        except KeyError as exc:
            raise ValueError(f"prediction does not contain horizon {horizon}") from exc


class ContinuousRiskPredictor:
    """Evaluate candidate prefixes with shared sampled deviations and dynamics."""

    def __init__(self, buildings, belief: DynamicsBelief, goals, *, seed=9173,
                 deviation_probability=.25, config=None):
        _validate_randomness(belief.samples, deviation_probability, seed)
        self.buildings = np.asarray(buildings, bool).copy()
        if self.buildings.ndim != 2 or not self.buildings.size:
            raise ValueError("buildings must be a nonempty two-dimensional map")
        self.buildings.flags.writeable = False
        self.belief, self.config = belief, config or DynamicsConfig()
        self.goals = np.array([as_point(p) for p in goals], float)
        if self.goals.shape != (belief.agent_count, 2):
            raise ValueError("one goal is required per UAV")
        if any(not legal_cell(self.buildings, tuple(p)) for row in belief.grid_positions for p in row):
            raise ValueError("physical belief has illegal grid support")
        self.seed, self.deviation_probability = int(seed), float(deviation_probability)
        self._trajectory_seeds = np.random.default_rng(seed).integers(0, 2**63, size=belief.samples, dtype=np.int64)
        self._project = lru_cache(maxsize=32768)(lambda p, r: reference_projection(self.buildings, p, r))
        self._cache = {}
        self._draw_cache = {}
        self._prefix_cache = {}
        self.evaluations = 0

    def evaluate(self, paths, holds=None, horizon=None):
        paths = tuple(tuple(as_point(p) for p in path) for path in paths)
        if len(paths) != self.belief.agent_count or any(len(p) < 2 for p in paths):
            raise ValueError("one nonempty candidate prefix is required per UAV")
        available = min(map(len, paths)) - 1
        horizon = available if horizon is None else int(horizon)
        if not 1 <= horizon <= available:
            raise ValueError("horizon must fit every candidate prefix")
        for path in paths:
            if any(not legal_transition(self.buildings, a, b) for a, b in zip(path, path[1:])):
                raise ValueError("candidate path contains an illegal graph transition")
        if holds is None:
            holds = tuple(tuple(p[t] == p[t + 1] for p in paths) for t in range(horizon))
        else:
            holds = tuple(tuple(bool(h) for h in row) for row in holds)
            if len(holds) < horizon or any(len(row) != len(paths) for row in holds[:horizon]):
                raise ValueError("holds must be step-major with one flag per UAV")
            holds = holds[:horizon]
        references = tuple(zip(*(p[1:horizon + 1] for p in paths)))
        return self.evaluate_references(references, holds)

    def evaluate_references(self, references, holds):
        """Predict the actual tracker inputs, including forward waypoint indices."""
        references = tuple(tuple(as_point(point) for point in row) for row in references)
        holds = tuple(tuple(bool(flag) for flag in row) for row in holds)
        horizon = len(references)
        fleet = self.belief.agent_count
        if not horizon or len(holds) != horizon or any(len(row) != fleet for row in (*references, *holds)):
            raise ValueError("command matrices must be step-major with one column per UAV")
        if any(not legal_cell(self.buildings, point) for row in references for point in row):
            raise ValueError("command contains a blocked or out-of-map reference")
        key = references, holds
        if key in self._cache:
            return self._cache[key]
        states = self.belief.grid_positions.copy()
        positions, velocities = self.belief.positions.copy(), self.belief.velocities.copy()
        samples, n = states.shape[:2]
        # Each particle has its own stream, so changing horizon preserves draws.
        if horizon not in self._draw_cache:
            self._draw_cache[horizon] = np.stack([
                np.random.default_rng(s).random((horizon, n))
                for s in self._trajectory_seeds], axis=1)
        draws = self._draw_cache[horizon]
        left, right = np.triu_indices(n, 1)
        pair_shape = (samples, len(left))
        contacts, close = np.zeros(pair_shape, bool), np.zeros(pair_shape, bool)
        obstacles, boundaries = np.zeros((samples, n), bool), np.zeros((samples, n), bool)
        discrete = np.zeros(samples, bool)
        initial_distance = np.linalg.norm(states - self.goals, axis=-1)
        waits = np.zeros(samples)
        interventions = np.zeros(samples)
        effort = np.zeros((samples, n))
        horizons = {}
        prefix = ()
        for t in range(horizon):
            refs = references[t]
            prefix += ((refs, holds[t]),)
            cached = self._prefix_cache.get(prefix)
            if cached is not None:
                (states, positions, velocities, discrete, contacts, close, obstacles,
                 boundaries, waits, interventions, effort, summary) = cached
                horizons[t + 1] = summary
                continue
            next_states, conflict, intervention = _advance_grid(self.buildings, states, refs, holds[t], draws[t], self.deviation_probability, self._project)
            waits = waits + np.all(next_states == states, axis=-1).sum(axis=-1)
            interventions = interventions + intervention.sum(axis=-1)
            physical = integrate_waypoints(positions, velocities, next_states, holds[t], self.buildings, self.config, collect_minimum=False)
            states, positions, velocities = next_states, physical.positions, physical.velocities
            discrete = discrete | conflict
            contacts = contacts | physical.pair_contacts
            close = close | physical.pair_close
            obstacles = obstacles | physical.obstacles
            boundaries = boundaries | physical.boundaries
            effort = effort + physical.acceleration_effort
            pair_matrix = np.zeros((samples, n, n), dtype=bool)
            pair_matrix[:, left, right] = close
            agent_unsafe = obstacles | boundaries | pair_matrix.any(axis=1) | pair_matrix.any(axis=2)
            pair_probabilities = close.mean(axis=0)
            progress = (initial_distance - np.linalg.norm(states - self.goals, axis=-1)).mean(axis=0)
            horizons[t + 1] = ContinuousHorizonRisk(
                t + 1, float(discrete.mean()), float(contacts.any(axis=1).mean()),
                float(close.any(axis=1).mean()), float((close & ~contacts).any(axis=1).mean()),
                float(obstacles.any(axis=1).mean()), float(boundaries.any(axis=1).mean()),
                float(agent_unsafe.any(axis=1).mean()), float(progress.sum()), tuple(map(float, progress)),
                float(waits.mean()), float(interventions.mean()), float(effort.mean()),
                tuple(map(float, agent_unsafe.mean(axis=0))),
                {(int(left[col]), int(right[col])): float(pair_probabilities[col])
                 for col in np.flatnonzero(pair_probabilities)},
            )
            if len(self._prefix_cache) >= 128:
                self._prefix_cache.pop(next(iter(self._prefix_cache)))
            self._prefix_cache[prefix] = (
                states, positions, velocities, discrete, contacts, close, obstacles,
                boundaries, waits, interventions, effort, horizons[t + 1],
            )
        result = ContinuousForecast(horizons, samples, self.seed, self.belief.telemetry_age)
        self.evaluations += 1
        if len(self._cache) >= 64:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = result
        return result
