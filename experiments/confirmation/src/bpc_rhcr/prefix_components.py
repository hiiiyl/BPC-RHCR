"""Exact prefix reuse on fixed empirical joint particles.

This partition covers all legal tracker actions over a fixed horizon. It
does not require independence between agents or between components. The
guarantee is about the represented joint samples and the implemented actuator.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Mapping

import numpy as np

from .continuous_risk import (
    ContinuousForecast,
    ContinuousHorizonRisk,
    DynamicsBelief,
    DynamicsConfig,
    advance_grid_particles,
    integrate_waypoints,
)
from .motion import legal_cell, reference_projection
from .types import as_point


def physical_interaction_groups(grid_states, positions, *, horizon, config=None):
    """Return conservative components for the entire fixed sampled support.

    The grid tracker advances by at most one Chebyshev cell per step, so
    endpoints, start occupancies and diagonal segments lie in the initial
    grid box inflated by the horizon. The actuator clamps velocity *before*
    each displacement, even for an initially overspeed particle. Therefore
    all continuous swept segments lie in a ball around the initial position
    with radius equal to the number of substeps times ``v_max * control_dt``.

    Compare agents in the same joint particle row. An edge is needed if
    either interaction is possible in any row. A fixed prefix candidate can
    change every reference and still remain inside these envelopes.
    """
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    grid = np.asarray(grid_states)
    physical = np.asarray(positions, dtype=float)
    if (grid.ndim != 3 or grid.shape[-1] != 2 or grid.shape != physical.shape
            or not grid.shape[0] or not grid.shape[1]):
        raise ValueError("positions must match the nonempty joint grid particles")
    if not np.isfinite(grid).all() or not np.equal(grid, np.floor(grid)).all():
        raise ValueError("grid particles must have finite integer coordinates")
    if not np.isfinite(physical).all():
        raise ValueError("physical positions must be finite")
    cfg = config or DynamicsConfig()
    fleet = grid.shape[1]
    left, right = np.triu_indices(fleet, 1)
    grid_deltas = grid[:, left].astype(float) - grid[:, right].astype(float)
    grid_overlap = np.max(np.abs(grid_deltas), axis=-1) <= 2 * horizon
    ticks = horizon * cfg.substeps_per_planning_step
    distance = 2 * ticks * cfg.control_dt * cfg.v_max + cfg.close_distance
    # Leave slack for rounding during the substep integrations and the norm.
    slack = 16 * (ticks + 1) * np.finfo(float).eps * max(1., distance, np.abs(physical).max())
    deltas = physical[:, left] - physical[:, right]
    physical_overlap = np.hypot(deltas[..., 0], deltas[..., 1]) <= distance + slack

    parent = list(range(fleet))

    def root(agent):
        while parent[agent] != agent:
            parent[agent] = parent[parent[agent]]
            agent = parent[agent]
        return agent

    for pair in np.flatnonzero((grid_overlap | physical_overlap).any(axis=0)):
        i, j = root(int(left[pair])), root(int(right[pair]))
        parent[max(i, j)] = min(i, j)
    groups = {}
    for agent in range(fleet):
        groups.setdefault(root(agent), []).append(agent)
    return tuple(tuple(group) for group in groups.values())


@dataclass(frozen=True)
class PartitionedHorizon:
    """Cumulative aligned particle masks and the usual forecast summary."""

    summary: ContinuousHorizonRisk
    discrete_conflict: np.ndarray
    contact: np.ndarray
    close: np.ndarray
    near: np.ndarray
    obstacle: np.ndarray
    boundary: np.ndarray
    unsafe: np.ndarray
    interventions: np.ndarray


@dataclass(frozen=True)
class PartitionedForecast:
    horizons: Mapping[int, PartitionedHorizon]
    samples: int
    seed: int
    telemetry_age: int
    groups: tuple[tuple[int, ...], ...]
    resimulated_groups: tuple[tuple[int, ...], ...]
    resimulated_steps: int

    def at(self, horizon):
        try:
            return self.horizons[horizon]
        except KeyError as exc:
            raise ValueError("prediction does not contain horizon") from exc

    def to_continuous(self):
        return ContinuousForecast({h: v.summary for h, v in self.horizons.items()},
                                  self.samples, self.seed, self.telemetry_age)


@dataclass(frozen=True)
class _GroupPrefix:
    states: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    discrete: np.ndarray
    contacts: np.ndarray
    close: np.ndarray
    obstacles: np.ndarray
    boundaries: np.ndarray
    waits: np.ndarray
    interventions: np.ndarray
    effort: np.ndarray


class PartitionedPhysicalForecast:
    """Evaluate references with component reuse and sample-aligned fleet risk.

    All groups use the original increasing agent-ID order in the filter and
    draw from the same seed stream as ``ContinuousRiskPredictor``. For each
    joint sample, distinct groups cannot affect one another's accepted grid
    endpoints or cross the physical close-distance threshold. Static obstacle
    and boundary checks depend only on the corresponding agent. We can reuse
    an unchanged group's prefix and then take the fleet event union on each
    original particle row.
    """

    def __init__(self, buildings, dynamics_belief: DynamicsBelief, *, horizon,
                 config=None, seed=9173, deviation_probability=.25, goals=None,
                 use_acceleration=True):
        if int(seed) != seed or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isfinite(deviation_probability) or not 0 <= deviation_probability <= 1:
            raise ValueError("deviation_probability must lie in [0, 1]")
        self.buildings = np.asarray(buildings, dtype=bool).copy()
        if self.buildings.ndim != 2 or not self.buildings.size:
            raise ValueError("buildings must be a nonempty two-dimensional map")
        self.buildings.flags.writeable = False
        self.belief = dynamics_belief
        self.config = config or DynamicsConfig()
        self.seed = int(seed)
        self.deviation_probability = float(deviation_probability)
        self.use_acceleration = use_acceleration
        self.groups = physical_interaction_groups(dynamics_belief.grid_positions,
                                                  dynamics_belief.positions,
                                                  horizon=horizon, config=self.config)
        self.horizon = int(horizon)
        grid = self.belief.grid_positions
        if any(not legal_cell(self.buildings, tuple(p)) for row in grid for p in row):
            raise ValueError("physical belief has illegal grid support")
        self._goals = None if goals is None else np.asarray(tuple(as_point(p) for p in goals), dtype=float)
        if self._goals is not None and self._goals.shape != (self.belief.agent_count, 2):
            raise ValueError("one goal is required per UAV")
        self._initial_distance = (None if self._goals is None
                                  else np.linalg.norm(grid - self._goals, axis=-1))
        seeds = np.random.default_rng(self.seed).integers(0, 2**63, size=self.belief.samples, dtype=np.int64)
        draws = np.stack([
            np.random.default_rng(s).random((self.horizon, self.belief.agent_count)) for s in seeds
        ], axis=1)
        self._draws = {group: draws[:, :, group] for group in self.groups}
        self._project = lru_cache(maxsize=32768)(lambda p, r: reference_projection(self.buildings, p, r))
        self._cache = {group: {} for group in self.groups}
        self._initial = {group: self._initial_prefix(group) for group in self.groups}

    def _initial_prefix(self, group):
        samples, count = self.belief.samples, len(group)
        return _GroupPrefix(
            self.belief.grid_positions[:, group], self.belief.positions[:, group], self.belief.velocities[:, group],
            np.zeros(samples, bool), np.zeros((samples, count * (count - 1) // 2), bool),
            np.zeros((samples, count * (count - 1) // 2), bool), np.zeros((samples, count), bool),
            np.zeros((samples, count), bool), np.zeros(samples, dtype=int),
            np.zeros((samples, count), dtype=int), np.zeros((samples, count)),
        )

    def evaluate_references(self, references, holds):
        refs = tuple(tuple(as_point(p) for p in row) for row in references)
        holds = tuple(tuple(bool(h) for h in row) for row in holds)
        steps = len(refs)
        if not 1 <= steps <= self.horizon or len(holds) != steps:
            raise ValueError("commands must fit the fixed interaction horizon")
        if any(len(row) != self.belief.agent_count for row in (*refs, *holds)):
            raise ValueError("one reference and hold flag per UAV per step is required")
        if any(not legal_cell(self.buildings, p) for row in refs for p in row):
            raise ValueError("command reference contains a blocked or out-of-map cell")
        prefixes = {}
        touched = []
        resimulated_steps = 0
        for group in self.groups:
            state, evaluated = self._evaluate_group(group, refs, holds)
            prefixes[group] = state
            resimulated_steps += evaluated
            if evaluated:
                touched.append(group)
        horizons = {h + 1: self._summarize(h + 1, {g: states[h] for g, states in prefixes.items()})
                    for h in range(steps)}
        return PartitionedForecast(horizons, self.belief.samples, self.seed, self.belief.telemetry_age,
                                   self.groups, tuple(touched), resimulated_steps)

    def evaluate(self, references, holds):
        return self.evaluate_references(references, holds)

    def _evaluate_group(self, group, refs, holds):
        previous = self._initial[group]
        cache = self._cache[group]
        key, states, evaluated = (), [], 0
        for t, (step_refs, step_holds) in enumerate(zip(refs, holds)):
            local_refs = tuple(step_refs[i] for i in group)
            local_holds = tuple(step_holds[i] for i in group)
            key += ((local_refs, local_holds),)
            current = cache.get(key)
            if current is None:
                current = self._step(previous, local_refs, local_holds, self._draws[group][t])
                if len(cache) >= 128:
                    cache.pop(next(iter(cache)))
                cache[key] = current
                evaluated += 1
            states.append(current)
            previous = current
        return states, evaluated

    def _step(self, previous, refs, holds, draws):
        states, conflict, interventions = advance_grid_particles(
            self.buildings, previous.states, refs, holds, draws, self.deviation_probability,
            self._project, use_acceleration=self.use_acceleration,
        )
        step = integrate_waypoints(previous.positions, previous.velocities, states, holds, self.buildings,
                                   self.config, use_acceleration=self.use_acceleration, collect_minimum=False)
        return _GroupPrefix(
            states, step.positions, step.velocities, previous.discrete | conflict,
            previous.contacts | step.pair_contacts, previous.close | step.pair_close,
            previous.obstacles | step.obstacles, previous.boundaries | step.boundaries,
            previous.waits + np.all(previous.states == states, axis=-1).sum(axis=1),
            previous.interventions + interventions, previous.effort + step.acceleration_effort,
        )

    def _summarize(self, horizon, prefixes):
        samples, fleet = self.belief.samples, self.belief.agent_count
        discrete, contact, close, near, obstacle, boundary = (np.zeros(samples, bool) for _ in range(6))
        waits = np.zeros(samples, int)
        interventions = np.zeros((samples, fleet), int)
        effort = np.zeros((samples, fleet))
        progress, agent_risk = np.zeros(fleet), np.zeros(fleet)
        pair_risks = {}
        for group, state in prefixes.items():
            discrete |= state.discrete
            contact |= state.contacts.any(axis=1)
            close |= state.close.any(axis=1)
            near |= (state.close & ~state.contacts).any(axis=1)
            obstacle |= state.obstacles.any(axis=1)
            boundary |= state.boundaries.any(axis=1)
            waits += state.waits
            interventions[:, group] = state.interventions
            effort[:, group] = state.effort
            if self._goals is not None:
                distance = np.linalg.norm(state.states - self._goals[list(group)], axis=-1)
                progress[list(group)] = (self._initial_distance[:, group] - distance).mean(axis=0)
            agent_event = state.obstacles | state.boundaries
            left, right = np.triu_indices(len(group), 1)
            for k in np.flatnonzero(state.close.any(axis=0)):
                i, j = int(left[k]), int(right[k])
                agent_event[:, i] |= state.close[:, k]
                agent_event[:, j] |= state.close[:, k]
                pair_risks[(group[i], group[j])] = float(state.close[:, k].mean())
            agent_risk[list(group)] = agent_event.mean(axis=0)
        unsafe = close | obstacle | boundary
        summary = ContinuousHorizonRisk(
            horizon, float(discrete.mean()), float(contact.mean()), float(close.mean()), float(near.mean()),
            float(obstacle.mean()), float(boundary.mean()), float(unsafe.mean()), float(progress.sum()),
            tuple(map(float, progress)), float(waits.mean()), float(interventions.sum(axis=1).mean()),
            float(effort.mean()), tuple(map(float, agent_risk)), pair_risks,
        )
        for mask in (discrete, contact, close, near, obstacle, boundary, unsafe, interventions):
            mask.flags.writeable = False
        return PartitionedHorizon(summary, discrete, contact, close, near, obstacle, boundary, unsafe, interventions)
