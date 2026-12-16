"""Optional compiled implementation of JBPR for the formal experiment."""
from functools import lru_cache

import numpy as np
from numba import njit

from .belief_predictive_rollout import JointBeliefPredictor
from .motion import legal_transition
from .types import HorizonRisk, PairRisk, RolloutResult, as_point


@njit(cache=True)
def _cross(ax, ay, ex, ey, bx, by, fx, fy):
    return (abs(ax-ex) == abs(ay-ey) == abs(bx-fx) == abs(by-fy) == 1
            and ax + ex == bx + fx and ay + ey == by + fy)


@njit(cache=True)
def _project(blocked, x, y, gx, gy):
    height, width = blocked.shape
    best_x, best_y, best = x, y, (x-gx)**2 + (y-gy)**2
    for ty in range(max(0, y-1), min(height, y+2)):
        for tx in range(max(0, x-1), min(width, x+2)):
            if blocked[ty, tx] or (tx != x and ty != y and (blocked[y, tx] or blocked[ty, x])):
                continue
            distance = (tx-gx)**2 + (ty-gy)**2
            if distance < best or (distance == best and (ty < best_y or (ty == best_y and tx < best_x))):
                best_x, best_y, best = tx, ty, distance
    return best_x, best_y


@njit(cache=True)
def _aggregate(blocked, states, refs, holds, tape, p):
    ns, n, _ = states.shape
    horizon = refs.shape[0]
    pair_counts = np.zeros((horizon, 4, n, n), np.int64)
    fleet_counts = np.zeros((horizon, 4), np.int64)
    proposals = np.empty((n, 2), np.int64)
    resolved = proposals.copy()
    seen = np.empty((2, n, n), np.bool_)
    attribution = np.empty((n, n), np.bool_)
    for s in range(ns):
        state = states[s].copy()
        seen[:] = False
        fleet_seen_conflict = False
        fleet_seen_intervention = False
        for t in range(horizon):
            for i in range(n):
                x, y = state[i]
                if not holds[t, i] and tape[s, t, i] >= p:
                    x, y = _project(blocked, x, y, refs[t, i, 0], refs[t, i, 1])
                proposals[i, 0], proposals[i, 1] = x, y

            attribution[:] = False
            for i in range(n):
                ax, ay = state[i]
                x, y = proposals[i]
                for j in range(i):
                    if _cross(ax, ay, x, y, state[j, 0], state[j, 1], resolved[j, 0], resolved[j, 1]):
                        x, y = ax, ay
                        attribution[j, i] = True
                        break
                if x != ax or y != ay:
                    for j in range(n):
                        if state[j, 0] == x and state[j, 1] == y:
                            attribution[min(i, j), max(i, j)] = True
                            x, y = ax, ay
                            break
                for j in range(i):
                    if resolved[j, 0] == x and resolved[j, 1] == y:
                        attribution[j, i] = True
                        x, y = ax, ay
                        break
                resolved[i, 0], resolved[i, 1] = x, y
                if x != proposals[i, 0] or y != proposals[i, 1]:
                    fleet_counts[t, 3] += 1
                    if not fleet_seen_intervention:
                        fleet_counts[t, 1] += 1
                        fleet_seen_intervention = True

            for i in range(n):
                ax, ay = state[i]
                x, y = proposals[i]
                for j in range(i + 1, n):
                    bx, by = state[j]
                    u, v = proposals[j]
                    conflict = ((x == u and y == v) or (x == bx and y == by)
                                or (u == ax and v == ay)
                                or _cross(ax, ay, x, y, bx, by, u, v))
                    if conflict:
                        fleet_counts[t, 2] += 1
                        pair_counts[t, 1, i, j] += 1
                        if not seen[0, i, j]:
                            pair_counts[t, 0, i, j] += 1
                            seen[0, i, j] = True
                        if not fleet_seen_conflict:
                            fleet_counts[t, 0] += 1
                            fleet_seen_conflict = True
                    if attribution[i, j]:
                        pair_counts[t, 3, i, j] += 1
                        if not seen[1, i, j]:
                            pair_counts[t, 2, i, j] += 1
                            seen[1, i, j] = True
            state[:] = resolved
    return pair_counts, fleet_counts


@lru_cache(maxsize=16)
def _draws(seeds, horizon, n):
    return np.stack([np.random.default_rng(seed).random((horizon, n)) for seed in seeds])


class CompiledJointBeliefPredictor(JointBeliefPredictor):
    """Same draws, projection, ordered filtering, and risk units as scalar JBPR."""
    def predict(self, belief, candidate_paths, horizon=None, *, explicit_holds=None,
                release_mask=None, samples=None, seed=None):
        paths = tuple(tuple(as_point(point) for point in path) for path in candidate_paths)
        if len(paths) != belief.agent_count:
            raise ValueError("one candidate path is required per belief agent")
        available = min(map(len, paths)) - 1
        horizon = available if horizon is None else int(horizon)
        if not 1 <= horizon <= available:
            raise ValueError("horizon must fit every candidate path")
        if any(not legal_transition(self.buildings, a, b)
               for path in paths for a, b in zip(path, path[1:])):
            raise ValueError("candidate path contains an illegal graph transition")
        count = self.samples if samples is None else int(samples)
        run_seed = self.seed if seed is None else int(seed)
        if count < 1 or run_seed < 0:
            raise ValueError("samples must be positive and seed nonnegative")
        self._validate_support(belief)
        rng = np.random.default_rng(run_seed)
        states = np.asarray(belief.sample(count, rng), dtype=np.int64)
        holds = np.asarray(self._prepare_holds(paths, horizon, explicit_holds, release_mask), dtype=bool)
        references = np.asarray(tuple(zip(*(path[1:horizon+1] for path in paths))), dtype=np.int64)
        n = belief.agent_count
        seeds = tuple(rng.integers(0, 2**63, size=count, dtype=np.int64))
        pair, fleet = _aggregate(self.buildings, states, references, holds,
                                 _draws(seeds, horizon, n), self.deviation_probability)
        first_steps = np.cumsum(pair[:, 0] * np.arange(1, horizon + 1)[:, None, None], axis=0)
        pair = np.cumsum(pair, axis=0)
        fleet = np.cumsum(fleet, axis=0)
        results = {}
        for t in range(horizon):
            risks = {}
            for i in range(n):
                for j in range(i + 1, n):
                    k = (i, j)
                    first, events, blocked, blocked_steps = map(int, pair[t, :, i, j])
                    risks[k] = PairRisk(k, first / count, blocked / count, events / count,
                                        int(first_steps[t, i, j]) / first if first else None,
                                        blocked_steps / count)
            conflict, intervention, events, interventions = map(int, fleet[t])
            results[t + 1] = HorizonRisk(t + 1, conflict / count, intervention / count,
                                         interventions / count, events / count, risks)
        return RolloutResult(count, horizon, results, run_seed, self.deviation_probability)
