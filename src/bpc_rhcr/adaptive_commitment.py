"""Risk-budgeted execution-prefix selection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .types import RolloutResult


@dataclass(frozen=True)
class CommitmentDecision:
    selected_horizon: int
    risk_budget: float
    selected_risk: float
    candidate_risks: dict[int, float]
    feasible_horizons: tuple[int, ...]
    over_budget: bool
    reason: str


class AdaptiveCommitmentController:
    """Choose the longest predicted prefix satisfying a fleet-level risk budget."""

    def __init__(
        self,
        candidate_horizons: Sequence[int] = (1, 2, 4, 6, 8),
        risk_budget: float = 0.05,
    ):
        horizons = tuple(sorted(set(int(h) for h in candidate_horizons)))
        if not horizons or horizons[0] < 1:
            raise ValueError("candidate_horizons must be positive")
        if not 0.0 <= risk_budget <= 1.0:
            raise ValueError("risk_budget must lie in [0, 1]")
        self.candidate_horizons = horizons
        self.risk_budget = float(risk_budget)

    def choose(self, rollout: RolloutResult) -> CommitmentDecision:
        candidates = tuple(h for h in self.candidate_horizons if h <= rollout.max_horizon)
        if not candidates:
            raise ValueError("no candidate commitment horizon fits the predicted plan")
        risks = {
            h: rollout.at(h).fleet_conflict_probability
            for h in candidates
        }
        feasible = tuple(h for h in candidates if risks[h] <= self.risk_budget)
        if feasible:
            selected = max(feasible)
            reason = "longest_prefix_within_fleet_risk_budget"
            over_budget = False
        else:
            selected = min(candidates)
            reason = "no_prefix_within_budget_select_shortest_and_flag"
            over_budget = True
        return CommitmentDecision(
            selected_horizon=selected,
            risk_budget=self.risk_budget,
            selected_risk=risks[selected],
            candidate_risks=risks,
            feasible_horizons=feasible,
            over_budget=over_budget,
            reason=reason,
        )
