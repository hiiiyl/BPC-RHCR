"""Graph tracker and ordered joint safety-filter model matching RCSR."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Sequence

import numpy as np

from .types import ConflictEvent, Point, AgentPair, as_point

TRACKING_MOVES = (
    (0, 0), (1, 0), (1, 1), (0, 1), (-1, 1),
    (-1, 0), (-1, -1), (0, -1), (1, -1),
)


def legal_cell(buildings: np.ndarray, point: Point) -> bool:
    x, y = point
    return 0 <= y < buildings.shape[0] and 0 <= x < buildings.shape[1] and not bool(buildings[y, x])


def legal_transition(buildings: np.ndarray, start: Point, end: Point) -> bool:
    if not legal_cell(buildings, start) or not legal_cell(buildings, end):
        return False
    dx, dy = end[0] - start[0], end[1] - start[1]
    if max(abs(dx), abs(dy)) > 1:
        return False
    if dx and dy:
        return not bool(buildings[start[1], end[0]]) and not bool(buildings[end[1], start[0]])
    return True


def reference_projection(buildings: np.ndarray, position: Point, reference: Point) -> Point:
    """Select the legal one-step tracker successor nearest to a reference."""
    candidates = [
        (position[0] + dx, position[1] + dy)
        for dx, dy in TRACKING_MOVES
        if legal_transition(
            buildings, position, (position[0] + dx, position[1] + dy)
        )
    ]
    if not candidates:
        raise RuntimeError("a valid UAV position must have a legal hold successor")
    return min(
        candidates,
        key=lambda point: (
            hypot(point[0] - reference[0], point[1] - reference[1]),
            point[1],
            point[0],
        ),
    )


def diagonals_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    if a == b or c == d:
        return False
    return (
        abs(a[0] - b[0]) == abs(a[1] - b[1]) == 1
        and abs(c[0] - d[0]) == abs(c[1] - d[1]) == 1
        and a[0] + b[0] == c[0] + d[0]
        and a[1] + b[1] == c[1] + d[1]
    )


def validate_joint_paths(
    buildings: np.ndarray,
    paths: Sequence[Sequence[Point]],
    starts: Sequence[Point] | None = None,
    *,
    forbid_following: bool = False,
) -> bool:
    """Validate a complete finite-horizon path family against RHCR conflicts."""
    if not paths:
        return starts is None or len(starts) == 0
    if any(not path for path in paths):
        return False
    lengths = {len(path) for path in paths}
    if len(lengths) != 1:
        return False
    if starts is not None and (
        len(paths) != len(starts)
        or any(tuple(path[0]) != tuple(start) for path, start in zip(paths, starts))
    ):
        return False
    normalized = [tuple(as_point(point) for point in path) for path in paths]
    for path in normalized:
        if any(not legal_cell(buildings, point) for point in path):
            return False
        if any(
            not legal_transition(buildings, left, right)
            for left, right in zip(path, path[1:])
        ):
            return False
    for time in range(len(normalized[0])):
        occupied = [path[time] for path in normalized]
        if len(set(occupied)) != len(occupied):
            return False
        if time == 0:
            continue
        for i in range(len(normalized)):
            for j in range(i + 1, len(normalized)):
                a0, a1 = normalized[i][time - 1], normalized[i][time]
                b0, b1 = normalized[j][time - 1], normalized[j][time]
                if a0 == b1 and b0 == a1 and a0 != a1:
                    return False
                if diagonals_cross(a0, a1, b0, b1):
                    return False
                if forbid_following and (
                    (a1 == b0 and a1 != a0)
                    or (b1 == a0 and b1 != b0)
                ):
                    return False
    return True


@dataclass(frozen=True)
class JointStepOutcome:
    positions: tuple[Point, ...]
    proposals: tuple[Point, ...]
    events: tuple[ConflictEvent, ...]
    intervention_agents: frozenset[int]
    intervention_pairs: frozenset[AgentPair]


def detect_conflict_events(
    positions: Sequence[Point], proposals: Sequence[Point], step: int
) -> tuple[ConflictEvent, ...]:
    """Record intended conflicts before the safety filter modifies proposals."""
    events: list[ConflictEvent] = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            pair = (i, j)
            a, b = positions[i], positions[j]
            pa, pb = proposals[i], proposals[j]
            if pa == pb:
                events.append(ConflictEvent(step, pair, "vertex_conflict"))
            if pa == b and pb == a and a != b:
                events.append(ConflictEvent(step, pair, "edge_swap"))
            elif pa == b or pb == a:
                events.append(ConflictEvent(step, pair, "occupied_vertex_entry"))
            if diagonals_cross(a, pa, b, pb):
                events.append(ConflictEvent(step, pair, "diagonal_crossing"))
    return tuple(events)


def resolve_joint_moves(
    buildings: np.ndarray,
    positions: Sequence[Point],
    proposals: Sequence[Point],
    step: int,
) -> JointStepOutcome:
    """Apply the RCSR ordered safety filter and attribute interventions.

    The order is intentionally identical to the reference execution model:
    graph legality, diagonal crossing against already accepted moves, no entry
    into any start-occupied cell, then no duplicate accepted endpoint.
    """
    if len(positions) != len(proposals):
        raise ValueError("one proposal is required per UAV")
    starts = tuple(as_point(point) for point in positions)
    raw = tuple(as_point(point) for point in proposals)
    events = list(detect_conflict_events(starts, raw, step))
    accepted: list[Point] = []
    intervention_agents: set[int] = set()
    intervention_pairs: set[AgentPair] = set()

    for i, proposed in enumerate(raw):
        current = starts[i]
        candidate = proposed
        blockers: set[int] = set()
        if not legal_transition(buildings, current, candidate):
            candidate = current
        if candidate != current:
            for j in range(i):
                if diagonals_cross(current, candidate, starts[j], accepted[j]):
                    blockers.add(j)
                    candidate = current
                    break
        if candidate != current and candidate in starts:
            blockers.update(j for j, point in enumerate(starts) if point == candidate)
            candidate = current
        if candidate in accepted:
            blockers.update(j for j, point in enumerate(accepted) if point == candidate)
            candidate = current
        if candidate != proposed:
            intervention_agents.add(i)
            for j in blockers:
                intervention_pairs.add((min(i, j), max(i, j)))
                events.append(ConflictEvent(step, (min(i, j), max(i, j)), "safety_filter_intervention"))
        accepted.append(candidate)

    if len(set(accepted)) != len(accepted):
        raise AssertionError("ordered safety filter produced duplicate occupied cells")
    return JointStepOutcome(
        tuple(accepted),
        raw,
        tuple(events),
        frozenset(intervention_agents),
        frozenset(intervention_pairs),
    )


def propose_joint_moves(
    buildings: np.ndarray,
    positions: Sequence[Point],
    references: Sequence[Point],
    explicit_holds: Sequence[bool],
    deviation_probability: float,
    rng,
) -> tuple[Point, ...]:
    if not (len(positions) == len(references) == len(explicit_holds)):
        raise ValueError("positions, references and hold flags must have equal length")
    proposals = []
    for position, reference, explicit_hold in zip(positions, references, explicit_holds):
        deviation_draw = rng.random()
        if explicit_hold or deviation_draw < deviation_probability:
            proposals.append(position)
        else:
            proposals.append(reference_projection(buildings, position, reference))
    return tuple(proposals)
