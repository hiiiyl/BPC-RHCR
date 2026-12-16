"""Risk-localized path repair with a strict fixed-path contract."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Mapping, Protocol, Sequence

import numpy as np

from .risk_conflict_graph import RiskConflictGraph, build_risk_conflict_graph
from .motion import validate_joint_paths
from .belief_predictive_rollout import JointBeliefPredictor
from .types import JointBelief, Point, RolloutResult


@dataclass(frozen=True)
class ComponentPlanResult:
    success: bool
    paths: Mapping[int, Sequence[Point]]
    blocker_ids: frozenset[int] = frozenset()
    reason: str = ""


class ComponentPlanner(Protocol):
    def plan_component(
        self,
        *,
        agent_ids: frozenset[int],
        starts: Sequence[Point],
        goals: Sequence[Point],
        current_paths: Sequence[Sequence[Point]],
        buildings,
        horizon: int,
    ) -> ComponentPlanResult:
        ...


@dataclass(frozen=True)
class RepairResult:
    paths: tuple[tuple[Point, ...], ...]
    rollout_before: RolloutResult
    rollout_after: RolloutResult
    graph_before: RiskConflictGraph
    graph_after: RiskConflictGraph
    repaired_components: tuple[tuple[int, ...], ...]
    expanded_components: tuple[tuple[int, ...], ...]
    rejected_components: tuple[tuple[int, ...], ...]
    failed_components: tuple[tuple[int, ...], ...]
    fallback_used: bool
    planning_attempts: int
    rejection_reasons: tuple[str, ...] = ()


class RiskAwareLocalRepair:
    """Repair only risk-connected UAV groups and preserve all other paths.

    A local proposal is accepted only if a common-random-number JBPR rerun
    improves the fleet risk score without exceeding the route-cost allowance.
    Infeasible repairs retain the original globally planned RCSR/RHCR paths.
    """

    def __init__(
        self,
        predictor: JointBeliefPredictor,
        *,
        risk_threshold: float = 0.05,
        intervention_threshold: float = 0.10,
        max_route_cost_increase: float = 0.15,
        min_score_improvement: float = 1e-3,
        intervention_weight: float = 0.25,
        max_component_expansions: int = 3,
        forbid_following: bool = False,
    ):
        if not 0 <= max_route_cost_increase:
            raise ValueError("max_route_cost_increase must be nonnegative")
        if min_score_improvement < 0 or intervention_weight < 0:
            raise ValueError("score parameters must be nonnegative")
        if max_component_expansions < 0:
            raise ValueError("max_component_expansions must be nonnegative")
        self.predictor = predictor
        self.risk_threshold = float(risk_threshold)
        self.intervention_threshold = float(intervention_threshold)
        self.max_route_cost_increase = float(max_route_cost_increase)
        self.min_score_improvement = float(min_score_improvement)
        self.intervention_weight = float(intervention_weight)
        self.max_component_expansions = int(max_component_expansions)
        self.forbid_following = bool(forbid_following)

    def repair(
        self,
        *,
        buildings,
        belief: JointBelief,
        starts: Sequence[Point],
        goals: Sequence[Point],
        candidate_paths: Sequence[Sequence[Point]],
        horizon: int,
        planner: ComponentPlanner,
        initial_rollout: RolloutResult | None = None,
        release_mask: Sequence[bool] | None = None,
        risk_threshold: float | None = None,
        intervention_threshold: float | None = None,
        forbid_following: bool = False,
    ) -> RepairResult:
        if not np.array_equal(self.predictor.buildings, np.asarray(buildings, dtype=bool)):
            raise ValueError("repair map differs from the JBPR prediction map")
        paths = tuple(tuple(tuple(point) for point in path) for path in candidate_paths)
        if len(paths) != belief.agent_count or len(starts) != belief.agent_count or len(goals) != belief.agent_count:
            raise ValueError("starts, goals, paths and belief must have the same fleet size")
        before = initial_rollout or self.predictor.predict(
            belief, paths, horizon=horizon, release_mask=release_mask
        )
        if before.deviation_probability != self.predictor.deviation_probability:
            raise ValueError("initial rollout and repair use different execution deviation probabilities")
        if before.max_horizon < horizon:
            raise ValueError("initial rollout does not cover the repair horizon")
        if risk_threshold is None:
            risk_threshold = self.risk_threshold
        if intervention_threshold is None:
            intervention_threshold = self.intervention_threshold
        graph_before = build_risk_conflict_graph(
            before.at(horizon),
            node_count=belief.agent_count,
            risk_threshold=risk_threshold,
            intervention_threshold=intervention_threshold,
        )
        current_rollout = before
        current_paths = paths
        repaired: list[tuple[int, ...]] = []
        expanded: list[tuple[int, ...]] = []
        rejected: list[tuple[int, ...]] = []
        failed: list[tuple[int, ...]] = []
        attempts = 0
        reasons = []

        for initial_component in graph_before.components():
            repair_ids = set(initial_component)
            expansion_count = 0
            accepted_component = False
            while True:
                attempts += 1
                proposal = planner.plan_component(
                    agent_ids=frozenset(repair_ids),
                    starts=starts,
                    goals=goals,
                    current_paths=current_paths,
                    buildings=buildings,
                    horizon=len(current_paths[0]) - 1,
                )
                if not proposal.success:
                    reasons.append(proposal.reason or 'planner_failed')
                    if not proposal.blocker_ids <= set(range(belief.agent_count)):
                        raise ValueError("component planner returned an invalid blocker ID")
                    new_blockers = set(proposal.blocker_ids) - repair_ids
                    if new_blockers and expansion_count < self.max_component_expansions:
                        repair_ids.update(new_blockers)
                        expansion_count += 1
                        continue
                    failed.append(tuple(sorted(repair_ids)))
                    break

                candidate = [list(path) for path in current_paths]
                for agent_id, path in proposal.paths.items():
                    if agent_id not in repair_ids:
                        raise ValueError("component planner changed an agent outside its repair set")
                    if len(path) != len(current_paths[agent_id]):
                        raise ValueError("repaired paths must preserve the planning-window length")
                    candidate[agent_id] = [tuple(point) for point in path]

                if not validate_joint_paths(
                    buildings,
                    candidate,
                    starts,
                    forbid_following=self.forbid_following or forbid_following,
                ):
                    reasons.append("fleet_window_invalid")
                    failed.append(tuple(sorted(repair_ids)))
                    break

                if tuple(map(tuple, candidate)) == current_paths:
                    reasons.append("identical_paths")
                    rejected.append(tuple(sorted(repair_ids)))
                    break

                candidate_rollout = self.predictor.predict(
                    belief,
                    candidate,
                    horizon=horizon,
                    release_mask=release_mask,
                    seed=before.seed,
                    samples=before.samples,
                )
                old_score = self._risk_score(current_rollout.at(horizon), horizon, belief.agent_count)
                new_score = self._risk_score(candidate_rollout.at(horizon), horizon, belief.agent_count)
                old_cost = self._path_cost(current_paths)
                new_cost = self._path_cost(candidate)
                cost_limit = old_cost * (1.0 + self.max_route_cost_increase)
                if (
                    new_score <= old_score - self.min_score_improvement
                    and new_cost <= cost_limit + 1e-9
                ):
                    current_paths = tuple(tuple(path) for path in candidate)
                    current_rollout = candidate_rollout
                    repaired.append(tuple(sorted(repair_ids)))
                    accepted_component = True
                else:
                    if new_score > old_score - self.min_score_improvement:
                        reasons.append("insufficient_fleet_score_improvement")
                    if new_cost > cost_limit + 1e-9:
                        reasons.append("route_cost_limit")
                    rejected.append(tuple(sorted(repair_ids)))
                break

            if expansion_count:
                expanded.append(tuple(sorted(repair_ids)))
            if not accepted_component and tuple(sorted(repair_ids)) not in failed and tuple(sorted(repair_ids)) not in rejected:
                rejected.append(tuple(sorted(repair_ids)))

        graph_after = build_risk_conflict_graph(
            current_rollout.at(horizon),
            node_count=belief.agent_count,
            risk_threshold=risk_threshold,
            intervention_threshold=intervention_threshold,
        )
        return RepairResult(
            paths=current_paths,
            rollout_before=before,
            rollout_after=current_rollout,
            graph_before=graph_before,
            graph_after=graph_after,
            repaired_components=tuple(repaired),
            expanded_components=tuple(expanded),
            rejected_components=tuple(dict.fromkeys(rejected)),
            failed_components=tuple(failed),
            fallback_used=bool(failed),
            planning_attempts=attempts,
            rejection_reasons=tuple(reasons),
        )

    def _risk_score(self, risk, horizon: int, agent_count: int) -> float:
        normalized_interventions = risk.expected_interventions / max(1, horizon * agent_count)
        return risk.fleet_conflict_probability + self.intervention_weight * normalized_interventions

    @staticmethod
    def _path_cost(paths: Sequence[Sequence[Point]]) -> float:
        total = 0.0
        for path in paths:
            total += sum(
                hypot(right[0] - left[0], right[1] - left[1])
                for left, right in zip(path, path[1:])
            )
        return total
