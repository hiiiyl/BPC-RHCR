"""Optional numerical acceleration of the continuous-risk reference actuator."""
from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit
    from .fast_rollout import _cross, _project
    AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in installations without extra
    AVAILABLE = False

    def njit(*args, **kwargs):
        return lambda function: function


@njit(cache=True)
def advance_grid_batch(buildings, states, refs, holds, draws, deviation_probability):
    """Audited tracker and ordered filter, with exactly the supplied draws."""
    samples, n = states.shape[:2]
    accepted = np.empty_like(states)
    conflicts = np.zeros(samples, np.bool_)
    interventions = np.zeros((samples, n), np.bool_)
    proposals = np.empty((n, 2), np.int64)
    for sample in range(samples):
        state = states[sample]
        for i in range(n):
            x, y = state[i]
            if not holds[i] and draws[sample, i] >= deviation_probability:
                x, y = _project(buildings, x, y, refs[i, 0], refs[i, 1])
            proposals[i, 0], proposals[i, 1] = x, y
        for i in range(n):
            ax, ay = state[i]
            x, y = proposals[i]
            for j in range(i + 1, n):
                bx, by = state[j]
                u, v = proposals[j]
                if ((x == u and y == v) or (x == bx and y == by) or (u == ax and v == ay)
                        or _cross(ax, ay, x, y, bx, by, u, v)):
                    conflicts[sample] = True
            for j in range(i):
                if _cross(ax, ay, x, y, state[j, 0], state[j, 1], accepted[sample, j, 0], accepted[sample, j, 1]):
                    x, y = ax, ay
                    break
            if x != ax or y != ay:
                for j in range(n):
                    if state[j, 0] == x and state[j, 1] == y:
                        x, y = ax, ay
                        break
            for j in range(i):
                if accepted[sample, j, 0] == x and accepted[sample, j, 1] == y:
                    x, y = ax, ay
                    break
            accepted[sample, i, 0], accepted[sample, i, 1] = x, y
            interventions[sample, i] = x != proposals[i, 0] or y != proposals[i, 1]
    return accepted, conflicts, interventions


@njit(cache=True)
def _point_segment_squared(x, y, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    t = min(1., max(0., ((x - ax) * dx + (y - ay) * dy) / length)) if length > 0 else 0.
    return (ax + t * dx - x)**2 + (ay + t * dy - y)**2


@njit(cache=True)
def _segment_rectangle_squared(ax, ay, bx, by, lx, ly, ux, uy):
    a_dx, a_dy = max(lx - ax, ax - ux, 0.), max(ly - ay, ay - uy, 0.)
    b_dx, b_dy = max(lx - bx, bx - ux, 0.), max(ly - by, by - uy, 0.)
    answer = min(a_dx * a_dx + a_dy * a_dy, b_dx * b_dx + b_dy * b_dy)
    for cx, cy in ((lx, ly), (lx, uy), (ux, ly), (ux, uy)):
        answer = min(answer, _point_segment_squared(cx, cy, ax, ay, bx, by))
    enter, leave, intersect = 0., 1., True
    for a, b, low, up in ((ax, bx, lx, ux), (ay, by, ly, uy)):
        delta = b - a
        if abs(delta) > 1e-15:
            one, two = (low - a) / delta, (up - a) / delta
            enter = max(enter, min(one, two))
            leave = min(leave, max(one, two))
        elif a < low or a > up:
            intersect = False
    return 0. if intersect and enter <= leave else answer


@njit(cache=True)
def integrate_batch(positions, velocities, targets, buildings, cell_size, dt,
                    substeps, v_max, a_max, radius, kp, kd, close_distance, collect_risk, collect_minimum):
    """Identical actuator and geometry to continuous_risk.integrate_waypoints."""
    p, v = positions.copy(), velocities.copy()
    samples, agents = p.shape[:2]
    pairs = agents * (agents - 1) // 2
    contacts, close = np.zeros((samples, pairs), np.bool_), np.zeros((samples, pairs), np.bool_)
    obstacles, boundaries = np.zeros((samples, agents), np.bool_), np.zeros((samples, agents), np.bool_)
    effort, minimum = np.zeros((samples, agents)), np.full((samples, pairs), np.inf)
    width, height = buildings.shape[1], buildings.shape[0]
    for _ in range(substeps):
        before = p.copy()
        for sample in range(samples):
            for agent in range(agents):
                ax = kp * (targets[sample, agent, 0] - p[sample, agent, 0]) - kd * v[sample, agent, 0]
                ay = kp * (targets[sample, agent, 1] - p[sample, agent, 1]) - kd * v[sample, agent, 1]
                norm = math.sqrt(ax * ax + ay * ay)
                if norm > a_max:
                    ax, ay = ax * a_max / norm, ay * a_max / norm
                effort[sample, agent] += (ax * ax + ay * ay) * dt
                vx, vy = v[sample, agent, 0] + ax * dt, v[sample, agent, 1] + ay * dt
                speed = math.sqrt(vx * vx + vy * vy)
                if speed > v_max:
                    vx, vy = vx * v_max / speed, vy * v_max / speed
                v[sample, agent, 0], v[sample, agent, 1] = vx, vy
                p[sample, agent, 0] += vx * dt
                p[sample, agent, 1] += vy * dt
            if not collect_risk:
                continue
            pair = 0
            for i in range(agents):
                for j in range(i + 1, agents):
                    ax = before[sample, i, 0] - before[sample, j, 0]
                    ay = before[sample, i, 1] - before[sample, j, 1]
                    bx = p[sample, i, 0] - p[sample, j, 0]
                    by = p[sample, i, 1] - p[sample, j, 1]
                    outside = (min(ax, bx) > close_distance or max(ax, bx) < -close_distance
                               or min(ay, by) > close_distance or max(ay, by) < -close_distance)
                    if collect_minimum or not outside:
                        squared = _point_segment_squared(0., 0., ax, ay, bx, by)
                        contacts[sample, pair] |= squared <= (2 * radius)**2
                        close[sample, pair] |= squared < close_distance**2 or squared <= (2 * radius)**2
                        if collect_minimum:
                            minimum[sample, pair] = min(minimum[sample, pair], math.sqrt(squared))
                    pair += 1
            for agent in range(agents):
                ax, ay = before[sample, agent, 0], before[sample, agent, 1]
                bx, by = p[sample, agent, 0], p[sample, agent, 1]
                boundaries[sample, agent] |= (min(ax, bx) < radius or min(ay, by) < radius
                                              or max(ax, bx) > width * cell_size - radius
                                              or max(ay, by) > height * cell_size - radius)
                if obstacles[sample, agent]:
                    continue
                left = max(0, int(math.ceil((min(ax, bx) - radius) / cell_size)) - 1)
                right = min(width - 1, int(math.floor((max(ax, bx) + radius) / cell_size)))
                lower = max(0, int(math.ceil((min(ay, by) - radius) / cell_size)) - 1)
                upper = min(height - 1, int(math.floor((max(ay, by) + radius) / cell_size)))
                for x in range(left, right + 1):
                    for y in range(lower, upper + 1):
                        if buildings[y, x] and _segment_rectangle_squared(ax, ay, bx, by,
                                x * cell_size, y * cell_size, (x + 1) * cell_size, (y + 1) * cell_size) <= radius**2:
                            obstacles[sample, agent] = True
    return p, v, contacts, close, obstacles, boundaries, effort, minimum
