"""Top-level BPC-RHCR cycle joining RHCR, JBPR, repair and commitment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .adaptive_commitment import AdaptiveCommitmentController, CommitmentDecision
from .risk_conflict_graph import RiskConflictGraph, build_risk_conflict_graph
from .risk_aware_local_repair import ComponentPlanner, RepairResult, RiskAwareLocalRepair
from .belief_predictive_rollout import JointBeliefPredictor
from .types import JointBelief, Point, RolloutResult


@dataclass(frozen=True)
class BPCPlanResult:
    paths: tuple[tuple[Point, ...], ...]
    risk_before: RolloutResult
    risk_after: RolloutResult
    graph_before: RiskConflictGraph
    graph_after: RiskConflictGraph
    commitment: CommitmentDecision
    repair: RepairResult | None
    rhcr_fallback: bool

    def command_references(self) -> tuple[tuple[Point, ...], ...]:
        """References to issue during the selected execution prefix."""
        h = self.commitment.selected_horizon
        return tuple(tuple(path[1 : h + 1]) for path in self.paths)


class BPCController:
    """A drop-in planning-cycle orchestrator around an existing RHCR planner.

    The supplied RHCR planner remains responsible for nominal global paths.
    BPC adds posterior-predictive risk evaluation, optional selective repair,
    and a risk-budgeted execution prefix without changing the RCSR estimator.
    """

    def __init__(
        self,
        predictor: JointBeliefPredictor,
        commitment_controller: AdaptiveCommitmentController,
        *,
        repair_engine: RiskAwareLocalRepair | None = None,
        graph_risk_threshold: float = 0.05,
        graph_intervention_threshold: float = 0.10,
    ):
        self.predictor = predictor
        self.commitment_controller = commitment_controller
        self.repair_engine = repair_engine
        self.graph_risk_threshold = float(graph_risk_threshold)
        self.graph_intervention_threshold = float(graph_intervention_threshold)

    def plan_cycle(
        self,
        *,
        buildings,
        starts: Sequence[Point],
        goals: Sequence[Point],
        belief: JointBelief,
        rhcr_planner,
        local_planner: ComponentPlanner | None = None,
        release_mask: Sequence[bool] | None = None,
    ) -> BPCPlanResult:
        paths = tuple(tuple(tuple(point) for point in path) for path in rhcr_planner.plan(
            buildings, list(starts), list(goals)
        ))
        if not paths:
            raise RuntimeError("RHCR returned an empty path family")
        max_horizon = min(len(path) for path in paths) - 1
        if max_horizon < 1:
            raise RuntimeError("RHCR paths contain no executable transition")
        risk_before = self.predictor.predict(
            belief, paths, horizon=max_horizon, release_mask=release_mask
        )
        graph_before = build_risk_conflict_graph(
            risk_before.at(max_horizon),
            node_count=belief.agent_count,
            risk_threshold=self.graph_risk_threshold,
            intervention_threshold=self.graph_intervention_threshold,
        )
        repair_result = None
        risk_after = risk_before
        graph_after = graph_before
        if self.repair_engine is not None and local_planner is not None and graph_before.edges:
            repair_result = self.repair_engine.repair(
                buildings=buildings,
                belief=belief,
                starts=starts,
                goals=goals,
                candidate_paths=paths,
                horizon=max_horizon,
                planner=local_planner,
                initial_rollout=risk_before,
                release_mask=release_mask,
            )
            paths = repair_result.paths
            risk_after = repair_result.rollout_after
            graph_after = repair_result.graph_after
        commitment = self.commitment_controller.choose(risk_after)
        return BPCPlanResult(
            paths=paths,
            risk_before=risk_before,
            risk_after=risk_after,
            graph_before=graph_before,
            graph_after=graph_after,
            commitment=commitment,
            repair=repair_result,
            rhcr_fallback=bool(getattr(rhcr_planner, "last_plan_fallback", False)),
        )
