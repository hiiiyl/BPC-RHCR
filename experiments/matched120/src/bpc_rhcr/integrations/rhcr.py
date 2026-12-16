"""Adapter that exposes the original RHCR space-time solver to local repair."""
from __future__ import annotations


class _BlockerCollector:
    def __init__(self):
        self.owners: set[int] = set()
        self.hard = 0
        self.forced_wait = 0

    def record(self, owners, kind: str) -> None:
        owners = {int(owner) for owner in owners if int(owner) >= 0}
        self.owners.update(owners)
        if kind == "forced_wait_blocker":
            self.forced_wait += len(owners)
        else:
            self.hard += len(owners)


class RHCRLocalPlannerAdapter:
    """ComponentPlanner adapter around urban_lifelong_planning.rhcr_adapted.

    The RCSR repository is imported at runtime; no source file in that
    repository is patched or copied into this project.
    """

    def __init__(self, goal_radius: float = 1.0, forbid_following: bool = False):
        self.goal_radius = float(goal_radius)
        self.forbid_following = bool(forbid_following)

    def plan_component(
        self,
        *,
        agent_ids,
        starts,
        goals,
        current_paths,
        buildings,
        horizon,
    ):
        from urban_lifelong_planning.rhcr_adapted import (
            ReservationTable,
            SpaceTimePrioritizedPlanner,
            validate_joint_paths,
        )
        from ..risk_aware_local_repair import ComponentPlanResult

        repair_ids = set(agent_ids)
        fixed_ids = set(range(len(current_paths))) - repair_ids
        reservations = ReservationTable(forbid_following=self.forbid_following)
        for fixed_id in sorted(fixed_ids):
            reservations.reserve(list(current_paths[fixed_id]), fixed_id)

        updated = [list(path) for path in current_paths]
        collector = _BlockerCollector()
        for agent_id in sorted(repair_ids):
            reservations.vertices[0] = {
                tuple(point): {other_id}
                for other_id, point in enumerate(starts)
                if other_id != agent_id
            }
            planner = SpaceTimePrioritizedPlanner(
                buildings, goal_radius=self.goal_radius
            )
            path = planner.path(
                tuple(starts[agent_id]),
                tuple(goals[agent_id]),
                horizon,
                reservations,
                blocker_collector=collector,
            )
            if path is None:
                return ComponentPlanResult(
                    False, {}, frozenset(collector.owners), "space_time_search_failed"
                )
            updated[agent_id] = list(path)
            reservations.reserve(path, agent_id)

        if not validate_joint_paths(
            buildings,
            updated,
            list(starts),
            horizon=horizon,
            forbid_following=self.forbid_following,
        ):
            return ComponentPlanResult(
                False, {}, frozenset(collector.owners), "joint_path_validation_failed"
            )
        return ComponentPlanResult(
            True,
            {agent_id: tuple(updated[agent_id]) for agent_id in repair_ids},
            frozenset(collector.owners),
            "repaired",
        )
