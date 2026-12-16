"""Allocate idle UAVs using causal expected distance to the service region."""
import numpy as np


class PosteriorServiceAllocator:
    """An adapter for RCSR's allocator interface, with sticky assignments upstream."""

    def __init__(self, marginals, goal_radius):
        self.marginals = marginals
        self.goal_radius = float(goal_radius)

    def allocate(self, buildings, positions, idle_uavs, target_positions, target_ages=None):
        from scipy.optimize import linear_sum_assignment
        from urban_lifelong_planning.rhcr_adapted import _goal_distance_map

        ids = sorted(target_positions)
        if not idle_uavs or not ids:
            return []
        mask = np.asarray(buildings, dtype=bool)
        payload = mask.tobytes()
        distance_maps = [
            _goal_distance_map(mask.shape, payload, tuple(target_positions[i]), self.goal_radius)
            for i in ids
        ]
        cost = np.empty((len(idle_uavs), len(ids)))
        for row, i in enumerate(idle_uavs):
            states = self.marginals[i]
            points = tuple(states)
            xy = np.asarray(points, dtype=int).T
            mass = np.asarray([states[p] for p in points])
            for column, distances in enumerate(distance_maps):
                values = distances[xy[1], xy[0]]
                cost[row, column] = np.where(np.isfinite(values), values, 1e6) @ mass
        rows, columns = linear_sum_assignment(cost)
        return [(idle_uavs[row], ids[column]) for row, column in zip(rows, columns)
                if cost[row, column] < 1e6]
