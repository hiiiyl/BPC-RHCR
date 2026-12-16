"""Paired first-service scoring on the discrete execution chain."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

import numpy as np

from .continuous_risk import advance_grid_particles
from .motion import TRACKING_MOVES, legal_cell, legal_transition, reference_projection
from .types import JointBelief, Point, as_point


@lru_cache(maxsize=128)
def _service_distances(shape, blocked_bytes, goal, goal_radius):
    """Use the pinned RCSR service map or its equivalent standalone graph search."""
    try:
        from urban_lifelong_planning.rhcr_adapted import _goal_distance_map

        return _goal_distance_map(shape, blocked_bytes, goal, goal_radius)
    except ModuleNotFoundError as exc:
        if exc.name not in {"urban_lifelong_planning", "scipy"}:
            raise

    buildings = np.frombuffer(blocked_bytes, dtype=bool).reshape(shape)
    y, x = np.indices(shape)
    service = ~buildings & (np.hypot(x - goal[0], y - goal[1]) <= goal_radius)
    distances = np.full(shape, np.inf)
    distances[service] = 0
    queue = deque(zip(x[service].tolist(), y[service].tolist()))
    while queue:
        start = queue.popleft()
        distance = distances[start[1], start[0]] + 1
        for dx, dy in TRACKING_MOVES[1:]:
            end = start[0] + dx, start[1] + dy
            if legal_transition(buildings, start, end) and np.isinf(distances[end[1], end[0]]):
                distances[end[1], end[0]] = distance
                queue.append(end)
    distances.flags.writeable = False
    return distances


@dataclass(frozen=True)
class ServicePrefixEvaluation:
    """Per-particle scores in the evaluator's fixed particle order.

    ``first_service`` uses one-based executed steps and H+1 for an assigned
    task that has not completed or an unassigned agent. ``service_value``
    sums H+1 minus that time across assigned agents. ``residual`` sums the
    graph distance of unfinished tasks, using map size + 1 for an unreachable
    region. ``interventions`` counts individual UAV-step filter interventions,
    and ``agent_interventions`` gives the mean count for each UAV.
    """

    horizon: int
    first_service: np.ndarray
    service_value: np.ndarray
    completed: np.ndarray
    residual: np.ndarray
    discrete_risks: Mapping[int, float]
    interventions: np.ndarray
    agent_interventions: np.ndarray
    agent_residual: np.ndarray
    terminal_positions: np.ndarray | None = None


class ServicePrefixEvaluator:
    """Score alternative issued commands on a fixed causal posterior tape."""

    def __init__(
        self,
        buildings: np.ndarray,
        belief: JointBelief,
        goals: Sequence[Point],
        assigned: Iterable[int],
        *,
        goal_radius: float = 1.0,
        samples: int = 128,
        seed: int = 9173,
        deviation_probability: float = 0.25,
        use_acceleration: bool = True,
    ):
        if int(samples) != samples or samples < 1 or int(seed) != seed or seed < 0:
            raise ValueError("samples must be a positive integer and seed a nonnegative integer")
        if not isfinite(deviation_probability) or not 0 <= deviation_probability <= 1:
            raise ValueError("deviation_probability must lie in [0, 1]")
        if not isfinite(goal_radius) or goal_radius < 0:
            raise ValueError("goal_radius must be finite and nonnegative")
        self.buildings = np.asarray(buildings, dtype=bool).copy()
        if self.buildings.ndim != 2 or not self.buildings.size:
            raise ValueError("buildings must be a nonempty two-dimensional grid")
        self.buildings.flags.writeable = False
        self.goals = tuple(as_point(point) for point in goals)
        self.fleet = belief.agent_count
        if len(self.goals) != self.fleet:
            raise ValueError("one goal is required per UAV")
        agent_ids = tuple(assigned)
        if any(int(i) != i or not 0 <= i < self.fleet for i in agent_ids):
            raise ValueError("assigned must contain valid UAV indices")
        self.assigned = tuple(sorted({int(i) for i in agent_ids}))
        self.samples = int(samples)
        self.seed = int(seed)
        self.deviation_probability = float(deviation_probability)
        self.use_acceleration = bool(use_acceleration)

        rng = np.random.default_rng(self.seed)
        initial = np.asarray(belief.sample(self.samples, rng))
        if not np.isfinite(initial).all() or not np.equal(initial, np.floor(initial)).all():
            raise ValueError("initial joint particles require integer coordinates")
        self.initial_states = initial.astype(np.int64, copy=False)
        support = np.unique(self.initial_states.reshape(-1, 2), axis=0)
        if any(not legal_cell(self.buildings, tuple(point)) for point in support):
            raise ValueError("initial joint particles require valid grid cells")
        self.initial_states.flags.writeable = False
        self._trajectory_seeds = rng.integers(0, 2**63, size=self.samples, dtype=np.int64)
        self._tape = None
        self._cache = {}

        mask = self.buildings.tobytes()
        self._distances = tuple(
            _service_distances(self.buildings.shape, mask, self.goals[i], float(goal_radius))
            for i in self.assigned
        )
        self._service_time_lower = np.maximum(1, self._distance_at(self.initial_states))
        self._project = lru_cache(maxsize=32768)(lambda p, r: reference_projection(self.buildings, p, r))

    def _distance_at(self, state):
        if not self.assigned:
            return np.empty((self.samples, 0))
        return np.column_stack([
            distances[state[:, i, 1], state[:, i, 0]]
            for i, distances in zip(self.assigned, self._distances)
        ])

    def optimistic_service_upper(self, horizon: int) -> float:
        """Upper bound the expected service value on the fixed particle tape.

        An agent moves at most one graph edge per step, and the first service
        check is after the first executed step. Coupling and deviations can
        delay service relative to this optimistic distance bound.
        """
        return float(self.optimistic_agent_service(horizon).sum())

    def optimistic_agent_service(self, horizon: int) -> np.ndarray:
        """Return each UAV's expected service-value ceiling on the fixed tape."""
        if int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        upper = np.zeros(self.fleet)
        upper[list(self.assigned)] = np.maximum(0, horizon + 1 - self._service_time_lower).mean(axis=0)
        upper.flags.writeable = False
        return upper

    def optimistic_agent_completions(self, horizon: int) -> np.ndarray:
        """Upper-bound per-UAV completion probabilities by the prefix end."""
        if int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        upper = np.zeros(self.fleet)
        upper[list(self.assigned)] = (self._service_time_lower <= horizon).mean(axis=0)
        upper.flags.writeable = False
        return upper

    def optimistic_agent_residual(self, horizon):
        """Lower bound unfinished graph distance after the fixed prefix."""
        if int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        distance = self._distance_at(self.initial_states)
        lower = np.where(np.isfinite(distance), np.maximum(0, distance - horizon),
                         self.buildings.size + 1)
        agents = np.zeros(self.fleet)
        agents[list(self.assigned)] = lower.mean(axis=0)
        return agents

    def evaluate(self, references, holds) -> ServicePrefixEvaluation:
        """Evaluate step-major reference points and explicit hold flags."""
        references = tuple(tuple(as_point(point) for point in row) for row in references)
        holds = tuple(tuple(bool(hold) for hold in row) for row in holds)
        horizon = len(references)
        if not horizon or len(holds) != horizon or any(len(row) != self.fleet for row in (*references, *holds)):
            raise ValueError("references and holds must have shape (horizon, fleet size)")
        if any(not legal_cell(self.buildings, point) for row in references for point in row):
            raise ValueError("command references require valid grid cells")
        key = references, holds
        if key in self._cache:
            return self._cache[key]
        if self._tape is None or len(self._tape) < horizon:
            self._tape = np.stack([
                np.random.default_rng(seed).random((horizon, self.fleet))
                for seed in self._trajectory_seeds
            ], axis=1)

        first = np.full((self.samples, len(self.assigned)), horizon + 1, dtype=np.int64)
        state = self.initial_states
        seen_conflict = np.zeros(self.samples, dtype=bool)
        intervention_counts = np.zeros((self.samples, self.fleet), dtype=np.int64)
        discrete_risks = {}
        for tick, (refs, step_holds, draws) in enumerate(zip(references, holds, self._tape), start=1):
            state, conflict, blocked = advance_grid_particles(
                self.buildings, state, refs, step_holds, draws, self.deviation_probability,
                self._project, use_acceleration=self.use_acceleration,
            )
            distance = self._distance_at(state)
            first[(first == horizon + 1) & (distance == 0)] = tick
            seen_conflict |= conflict
            discrete_risks[tick] = float(seen_conflict.mean())
            intervention_counts += blocked

        first_service = np.full((self.samples, self.fleet), horizon + 1, dtype=np.int64)
        first_service[:, self.assigned] = first
        completed = (first <= horizon).sum(axis=1)
        service_value = (horizon + 1 - first).sum(axis=1)
        finite_distance = np.where(np.isfinite(distance), distance, self.buildings.size + 1)
        remaining = np.where(first <= horizon, 0, finite_distance)
        residual = remaining.sum(axis=1)
        agent_residual = np.zeros(self.fleet)
        agent_residual[list(self.assigned)] = remaining.mean(axis=0)
        interventions = intervention_counts.sum(axis=1)
        agent_interventions = intervention_counts.mean(axis=0)

        for values in (first_service, completed, service_value, residual, interventions, agent_interventions, agent_residual):
            values.flags.writeable = False
        result = ServicePrefixEvaluation(
            horizon, first_service, service_value, completed, residual,
            MappingProxyType(discrete_risks), interventions, agent_interventions, agent_residual,
            state,
        )
        if len(self._cache) >= 128:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = result
        return result
