"""Task progress on causal, task-conditioned joint RCSR rollout samples."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from .continuous_risk import advance_grid_particles
from .motion import legal_cell, legal_transition, reference_projection
from .types import as_point


@dataclass(frozen=True)
class ProgressRollout:
    horizon: int
    progress: float
    per_agent_progress: tuple[float, ...]
    expected_waits: float
    smoothness: float


class JointProgressEvaluator:
    """Compare expected executed progress using a fixed joint posterior tape.

    The supplied belief contains task-history conditioning. Initial joint states
    and independent per-trajectory random streams are fixed at construction, so
    all candidate comparisons share their state and deviation samples. Progress
    is the Euclidean distance reduction to the *current* task goal after the
    ordered execution filter, rather than nominal waypoint displacement. Future
    task replacements are deliberately not guessed.
    """

    def __init__(self, predictor, belief, goals, samples=32, seed=None, *, use_acceleration=True):
        if int(samples) != samples or samples < 1:
            raise ValueError("samples must be a positive integer")
        run_seed = predictor.seed if seed is None else seed
        if int(run_seed) != run_seed or run_seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.goals = tuple(as_point(point) for point in goals)
        if len(self.goals) != belief.agent_count:
            raise ValueError("one goal is required per belief agent")
        self.buildings = predictor.buildings
        self.deviation_probability = predictor.deviation_probability
        self.samples = int(samples)
        self.seed = int(run_seed)
        self.use_acceleration = bool(use_acceleration)
        rng = np.random.default_rng(self.seed)
        self.initial_states = belief.sample(self.samples, rng)
        if any(not legal_cell(self.buildings, point) for state in self.initial_states for point in state):
            raise ValueError("joint posterior contains a blocked or out-of-map position")
        self.trajectory_seeds = rng.integers(0, 2**63, size=self.samples, dtype=np.int64)
        self._cache = {}
        self._tapes = {}

        @lru_cache(maxsize=32768)
        def project(position, reference):
            return reference_projection(self.buildings, position, reference)

        self._project = project

    def evaluate(self, paths, holds=None, horizon=None):
        paths = tuple(tuple(as_point(point) for point in path) for path in paths)
        fleet = len(self.goals)
        if len(paths) != fleet or any(len(path) < 2 for path in paths):
            raise ValueError("one executable candidate path is required per UAV")
        available = min(len(path) - 1 for path in paths)
        horizon = available if horizon is None else horizon
        if int(horizon) != horizon or horizon < 1 or horizon > available:
            raise ValueError("horizon must fit every candidate path")
        horizon = int(horizon)
        if any(not legal_transition(self.buildings, a, b)
               for path in paths for a, b in zip(path, path[1:])):
            raise ValueError("candidate path contains an illegal graph transition")
        if holds is None:
            holds = tuple(tuple(path[t] == path[t - 1] for path in paths) for t in range(1, horizon + 1))
        elif len(holds) != horizon or any(len(row) != fleet for row in holds):
            raise ValueError("holds must have shape (horizon, fleet size)")
        else:
            holds = tuple(tuple(bool(x) for x in row) for row in holds)
        key = paths, holds, horizon
        if key in self._cache:
            return self._cache[key]
        progress = np.zeros((horizon, fleet), dtype=np.float64)
        waits = np.zeros(horizon, dtype=np.float64)
        smoothness = np.zeros(horizon, dtype=np.float64)
        references = tuple(zip(*(path[1:horizon + 1] for path in paths)))
        state = np.asarray(self.initial_states, dtype=np.int64)
        goals = np.asarray(self.goals, dtype=np.float64)
        offset = state - goals
        initial_distances = np.hypot(offset[..., 0], offset[..., 1])
        # Stack per-trajectory streams along the sample axis, preserving exactly
        # the scalar RNG consumption and short/long-prefix correspondence.
        if horizon not in self._tapes:
            self._tapes[horizon] = np.stack([np.random.default_rng(seed).random((horizon, fleet))
                                             for seed in self.trajectory_seeds], axis=1)
        draws = self._tapes[horizon]
        stalled = np.zeros(self.samples)
        acceleration_cost = np.zeros(self.samples)
        previous_displacement = np.zeros_like(state)
        for t, (refs, commands) in enumerate(zip(references, holds)):
            updated, _, _ = advance_grid_particles(
                self.buildings, state, refs, commands, draws[t], self.deviation_probability,
                self._project, use_acceleration=self.use_acceleration,
            )
            displacement = updated - state
            stalled += np.all(displacement == 0, axis=-1).sum(axis=1)
            acceleration_cost += ((displacement - previous_displacement) ** 2).sum(axis=(1, 2))
            offset = updated - goals
            remaining = np.hypot(offset[..., 0], offset[..., 1])
            progress[t] = (initial_distances - remaining).mean(axis=0)
            waits[t] = stalled.mean()
            smoothness[t] = acceleration_cost.mean()
            previous_displacement = displacement
            state = updated
        result = {t + 1: ProgressRollout(t + 1, float(progress[t].sum()),
                                        tuple(float(x) for x in progress[t]),
                                        float(waits[t]), float(smoothness[t]))
                  for t in range(horizon)}
        # Bound memory if an evaluator is deliberately reused beyond one cycle.
        if len(self._cache) >= 128:
            self._cache.clear()
        self._cache[key] = result
        return result
