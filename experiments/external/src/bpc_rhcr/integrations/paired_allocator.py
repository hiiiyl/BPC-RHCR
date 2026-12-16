"""Retain the RCSR task assignment when paired route savings are uncertain."""
from __future__ import annotations

from math import isfinite

import numpy as np

from .posterior_allocator import PosteriorServiceAllocator


class PairedServiceAllocator(PosteriorServiceAllocator):
    """Compare two complete assignments on identical posterior launch states.

    RCSR's existing sticky-assignment and task-pool mechanics stay in the
    caller. Only the match for agents currently idle can change.
    """

    def __init__(self, incumbent, belief, marginals, goal_radius, *,
                 seed=9173, samples=64, min_savings=1., min_win_fraction=.75):
        super().__init__(marginals, goal_radius)
        if int(samples) != samples or samples < 1 or not isfinite(min_savings) or min_savings < 0:
            raise ValueError("invalid assignment sampling budget or savings threshold")
        if not 0 <= min_win_fraction <= 1:
            raise ValueError("assignment win fraction must lie in [0,1]")
        self.incumbent, self.belief = incumbent, belief
        self.seed, self.samples = seed, int(samples)
        self.min_savings, self.min_win_fraction = min_savings, min_win_fraction
        self.diagnostics = {}

    def allocate(self, buildings, positions, idle_uavs, target_positions, target_ages=None):
        from urban_lifelong_planning.rhcr_adapted import _goal_distance_map

        old = self.incumbent.allocate(buildings, positions, idle_uavs, target_positions, target_ages)
        self.diagnostics = {"proposed": False, "changed": False}
        if not idle_uavs or not target_positions:
            return old
        candidate = super().allocate(buildings, positions, idle_uavs, target_positions, target_ages)
        if set(candidate) == set(old) or {i for i, _ in candidate} != {i for i, _ in old}:
            return old
        mask = np.asarray(buildings, dtype=bool)
        payload = mask.tobytes()
        samples = np.asarray(self.belief.sample(self.samples, np.random.default_rng(self.seed)))
        goals = {task: _goal_distance_map(mask.shape, payload, tuple(target_positions[task]), self.goal_radius)
                 for _, task in (*old, *candidate)}

        def costs(assignments):
            total = np.zeros(self.samples)
            for agent, task in assignments:
                position = samples[:, agent]
                distance = goals[task][position[:, 1], position[:, 0]]
                total += np.where(np.isfinite(distance), distance, mask.size + 1)
            return total

        difference = costs(old) - costs(candidate)
        mean = float(difference.mean())
        win = float((difference > 0).mean())
        changed = mean >= self.min_savings and win >= self.min_win_fraction
        self.diagnostics = {"proposed": True, "changed": changed,
                            "paired_mean_savings": mean, "paired_win_fraction": win}
        return candidate if changed else old
