"""Short-prefix risk conditional on a causal joint posterior."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import hypot, prod

import numpy as np

from .motion import reference_projection, _diagonal_midpoint


class FirstStepRisk:
    """Integrate Bernoulli holds exactly for each retained joint state."""

    def __init__(self, predictor, belief, goals, *, seed, samples):
        self.buildings = predictor.buildings
        self.goals = tuple(goals)
        self.move_probability = 1.0 - predictor.deviation_probability
        self.agent_count = belief.agent_count
        if belief.support_size <= samples:
            states = {}
            for factors in product(*(factor.states for factor in belief.factors)):
                state = [None] * belief.agent_count
                for factor, (points, _) in zip(belief.factors, factors):
                    for i, point in zip(factor.agent_ids, points):
                        state[i] = point
                states[tuple(state)] = prod(weight for _, weight in factors)
            self.states = tuple(states.items())
        else:
            draws = Counter(belief.sample(samples, np.random.default_rng(seed)))
            self.states = tuple((state, count / samples) for state, count in draws.items())
        self._projects = {}
        self._forecasts = {}

    def _projection(self, start, ref):
        key = start, ref
        if key not in self._projects:
            self._projects[key] = reference_projection(self.buildings, start, ref)
        return self._projects[key]

    def evaluate(self, references, holds):
        key = tuple(references), tuple(holds)
        if key not in self._forecasts:
            self._forecasts[key] = self._evaluate(*key)
        return self._forecasts[key]

    def _evaluate(self, references, holds):
        total = 0.0
        progress = 0.0
        pair_risk = Counter()
        causes = Counter()
        p = self.move_probability
        for state, weight in self.states:
            ends = [start if hold else self._projection(start, ref)
                    for start, ref, hold in zip(state, references, holds)]
            state_clauses = set()
            implicated = {}
            owners = {position: i for i, position in enumerate(state)}
            destinations = defaultdict(list)
            diagonals = defaultdict(list)
            for i, end in enumerate(ends):
                if end == state[i]:
                    continue
                start, end, goal = state[i], ends[i], self.goals[i]
                progress += weight * p * (hypot(start[0]-goal[0], start[1]-goal[1])
                                          - hypot(end[0]-goal[0], end[1]-goal[1]))
                if end in owners:
                    j = owners[end]
                    pair = tuple(sorted((i, j)))
                    implicated.setdefault(pair, set()).add(1 << i)
                    state_clauses.add(1 << i)
                    causes[i] += weight * p
                destinations[end].append(i)
                midpoint = _diagonal_midpoint(start, end)
                if midpoint is not None:
                    diagonals[midpoint].append(i)
            joint_moves = set()
            for group in (destinations, diagonals):
                for agents in group.values():
                    joint_moves.update(combinations(agents, 2))
            for i, j in joint_moves:
                clause = (1 << i) | (1 << j)
                implicated.setdefault((i, j), set()).add(clause)
                state_clauses.add(clause)
                causes[i] += weight * p * p
                causes[j] += weight * p * p
            total += weight * _conflict_probability(tuple(sorted(state_clauses)), p)
            for pair, clauses in implicated.items():
                pair_risk[pair] += weight * _conflict_probability(tuple(sorted(clauses)), p)
        return min(1., max(0., total)), progress, pair_risk, causes


@lru_cache(maxsize=16384)
def _conflict_probability(clauses, move_probability):
    if not clauses:
        return 0.0
    if 0 in clauses:
        return 1.0
    p = move_probability
    bit = min(clauses)
    bit &= -bit
    without = tuple(clause for clause in clauses if not clause & bit)
    with_move = tuple(sorted({clause & ~bit for clause in clauses}))
    return (1.0 - p) * _conflict_probability(without, p) + p * _conflict_probability(with_move, p)


def choose_first_holds(model, references, nominal_holds, budget, recovery_agents=()):
    """Find a high-progress one-step command under the same fleet risk budget."""
    holds = tuple(nominal_holds)
    risk, progress, _, causes = model.evaluate(references, holds)
    if risk > budget:
        while risk > budget and causes:
            options = []
            for i in sorted(causes, key=lambda i: (-causes[i], i))[:6]:
                trial = tuple(hold or j == i for j, hold in enumerate(holds))
                candidate = model.evaluate(references, trial)
                if candidate[0] < risk - 1e-12:
                    options.append((trial, candidate))
            if not options:
                break
            feasible = [item for item in options if item[1][0] <= budget]
            if feasible:
                holds, (risk, progress, _, causes) = max(feasible, key=lambda item: (item[1][1], -item[1][0]))
            else:
                holds, (risk, progress, _, causes) = min(options, key=lambda item: (item[1][0], -item[1][1]))
    # Release a terminal hold only when the posterior predicts useful progress.
    for i in recovery_agents:
        if not holds[i]:
            continue
        trial = tuple(hold and j != i for j, hold in enumerate(holds))
        trial_risk, trial_progress, _, _ = model.evaluate(references, trial)
        if trial_risk <= budget and trial_progress > progress + 1e-9:
            holds, risk, progress = trial, trial_risk, trial_progress
    return holds, risk, progress
