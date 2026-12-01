"""Risk-weighted conflict graph built from JBPR trajectory-level estimates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .types import AgentPair, HorizonRisk, PairRisk


@dataclass(frozen=True)
class RiskEdge:
    agents: AgentPair
    risk_probability: float
    intervention_probability: float
    expected_conflict_events: float
    mean_first_conflict_step: float | None
    expected_pair_interventions: float
    weight: float


@dataclass(frozen=True)
class RiskConflictGraph:
    node_count: int
    edges: tuple[RiskEdge, ...]
    risk_threshold: float
    intervention_threshold: float

    @property
    def affected_agents(self) -> frozenset[int]:
        return frozenset(agent for edge in self.edges for agent in edge.agents)

    def components(self) -> tuple[tuple[int, ...], ...]:
        adjacency = {agent: set() for agent in range(self.node_count)}
        for edge in self.edges:
            left, right = edge.agents
            adjacency[left].add(right)
            adjacency[right].add(left)
        seen: set[int] = set()
        components = []
        for root in range(self.node_count):
            if root in seen or not adjacency[root]:
                continue
            stack = [root]
            seen.add(root)
            members = []
            while stack:
                current = stack.pop()
                members.append(current)
                for neighbor in sorted(adjacency[current] - seen):
                    seen.add(neighbor)
                    stack.append(neighbor)
            components.append(tuple(sorted(members)))
        return tuple(sorted(components))


def build_risk_conflict_graph(
    horizon_risk: HorizonRisk,
    *,
    node_count: int,
    risk_threshold: float = 0.05,
    intervention_threshold: float = 0.10,
    impact_costs: Mapping[AgentPair, float] | None = None,
) -> RiskConflictGraph:
    if node_count < 1:
        raise ValueError("node_count must be positive")
    if not 0 <= risk_threshold <= 1 or not 0 <= intervention_threshold <= 1:
        raise ValueError("risk thresholds must lie in [0, 1]")
    costs = impact_costs or {}
    edges = []
    for pair, risk in sorted(horizon_risk.pair_risks.items()):
        if pair[0] < 0 or pair[1] >= node_count or pair[0] >= pair[1]:
            raise ValueError(f"invalid pair index {pair}")
        if (
            (risk.conflict_probability == 0 or risk.conflict_probability < risk_threshold)
            and (risk.intervention_probability == 0 or risk.intervention_probability < intervention_threshold)
        ):
            continue
        impact = float(costs.get(pair, 1.0))
        if impact < 0:
            raise ValueError("impact costs must be nonnegative")
        weight = impact * (
            risk.conflict_probability + risk.intervention_probability
        )
        edges.append(
            RiskEdge(
                agents=pair,
                risk_probability=risk.conflict_probability,
                intervention_probability=risk.intervention_probability,
                expected_conflict_events=risk.expected_conflict_events,
                mean_first_conflict_step=risk.mean_first_conflict_step,
                expected_pair_interventions=risk.expected_pair_interventions,
                weight=weight,
            )
        )
    return RiskConflictGraph(
        node_count=node_count,
        edges=tuple(edges),
        risk_threshold=float(risk_threshold),
        intervention_threshold=float(intervention_threshold),
    )
