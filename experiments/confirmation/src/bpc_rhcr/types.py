"""Typed representations shared by the BPC-RHCR pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

Point = tuple[int, int]
JointState = tuple[Point, ...]
AgentPair = tuple[int, int]


def as_point(value: Sequence[int]) -> Point:
    if len(value) != 2:
        raise ValueError("a grid point must have two coordinates")
    x, y = value
    if int(x) != x or int(y) != y:
        raise ValueError("grid coordinates must be integers")
    return int(x), int(y)


@dataclass(frozen=True)
class ComponentFactor:
    """A joint posterior factor for one disconnected RCSR interaction component.

    Each state stores positions in the exact order given by agent_ids. Correlation
    between agents in this factor is preserved; it is never replaced by a product
    of marginal distributions.
    """

    agent_ids: tuple[int, ...]
    states: tuple[tuple[JointState, float], ...]

    def __post_init__(self) -> None:
        if not self.agent_ids or len(set(self.agent_ids)) != len(self.agent_ids):
            raise ValueError("component agent_ids must be nonempty and unique")
        if not self.states:
            raise ValueError("a component posterior must have positive support")
        total = 0.0
        seen = set()
        for state, mass in self.states:
            if len(state) != len(self.agent_ids):
                raise ValueError("joint state width must match component agent_ids")
            if len(set(state)) != len(state):
                raise ValueError("a joint component state cannot occupy one cell with two UAVs")
            if state in seen:
                raise ValueError("component states must be unique; aggregate duplicate mass first")
            seen.add(state)
            if not isfinite(mass) or mass <= 0:
                raise ValueError("component state masses must be finite and positive")
            total += mass
        if abs(total - 1.0) > 1e-8:
            raise ValueError(f"component posterior must be normalized; received mass {total}")

    @classmethod
    def from_mapping(
        cls, agent_ids: Sequence[int], states: Mapping[Sequence[Sequence[int]], float]
    ) -> "ComponentFactor":
        ids = tuple(int(i) for i in agent_ids)
        aggregate: dict[JointState, float] = {}
        for raw_state, raw_mass in states.items():
            state = tuple(as_point(point) for point in raw_state)
            mass = float(raw_mass)
            if not isfinite(mass) or mass < 0:
                raise ValueError("state masses must be finite and nonnegative")
            if mass:
                aggregate[state] = aggregate.get(state, 0.0) + mass
        total = sum(aggregate.values())
        if total <= 0:
            raise ValueError("component posterior has zero total mass")
        ordered = tuple(
            (state, mass / total)
            for state, mass in sorted(aggregate.items(), key=lambda item: item[0])
        )
        return cls(ids, ordered)

    @property
    def support_size(self) -> int:
        return len(self.states)


@dataclass(frozen=True)
class JointBelief:
    """Factorized joint belief emitted by the RCSR component decomposition.

    Disconnected components are independent under the RCSR component model.
    Dependence within every component remains represented by its joint states.
    """

    agent_count: int
    factors: tuple[ComponentFactor, ...]
    source: str = "RCSR-component-task-history"
    factorization: str = "independent-disconnected-components"

    def __post_init__(self) -> None:
        if self.agent_count < 1:
            raise ValueError("agent_count must be positive")
        if not self.factors:
            raise ValueError("at least one component factor is required")
        covered = [agent for factor in self.factors for agent in factor.agent_ids]
        if sorted(covered) != list(range(self.agent_count)):
            raise ValueError("component factors must partition agent IDs 0..N-1 exactly once")
        previous_cells = set()
        for factor in self.factors:
            cells = {point for state, _ in factor.states for point in state}
            if previous_cells & cells:
                raise ValueError("independent posterior factors have overlapping position support")
            previous_cells.update(cells)

    @property
    def support_size(self) -> int:
        size = 1
        for factor in self.factors:
            size *= factor.support_size
        return size

    def sample(self, count: int, rng) -> tuple[JointState, ...]:
        """Sample full joint states, preserving within-component correlations."""
        if count < 1:
            raise ValueError("sample count must be positive")
        samples: list[list[Point | None]] = [
            [None] * self.agent_count for _ in range(count)
        ]
        for factor in self.factors:
            probabilities = [mass for _, mass in factor.states]
            selected = rng.choice(len(factor.states), size=count, p=probabilities)
            for row, state_index in enumerate(selected):
                state, _ = factor.states[int(state_index)]
                for local_index, agent_id in enumerate(factor.agent_ids):
                    samples[row][agent_id] = state[local_index]
        if any(point is None for row in samples for point in row):
            raise AssertionError("joint factor sampling left an agent unassigned")
        return tuple(tuple(row) for row in samples)  # type: ignore[arg-type]

    def marginals(self) -> tuple[dict[Point, float], ...]:
        result: list[dict[Point, float]] = [dict() for _ in range(self.agent_count)]
        for factor in self.factors:
            for state, mass in factor.states:
                for local_index, agent_id in enumerate(factor.agent_ids):
                    point = state[local_index]
                    result[agent_id][point] = result[agent_id].get(point, 0.0) + mass
        return tuple(result)


@dataclass(frozen=True)
class ConflictEvent:
    step: int
    agents: AgentPair
    kind: str


@dataclass(frozen=True)
class PairRisk:
    agents: AgentPair
    conflict_probability: float
    intervention_probability: float
    expected_conflict_events: float
    mean_first_conflict_step: float | None
    expected_pair_interventions: float


@dataclass(frozen=True)
class HorizonRisk:
    horizon: int
    fleet_conflict_probability: float
    fleet_intervention_probability: float
    expected_interventions: float
    expected_conflict_events: float
    pair_risks: Mapping[AgentPair, PairRisk]


@dataclass(frozen=True)
class RolloutResult:
    samples: int
    max_horizon: int
    horizons: Mapping[int, HorizonRisk]
    seed: int
    deviation_probability: float

    def at(self, horizon: int) -> HorizonRisk:
        try:
            return self.horizons[horizon]
        except KeyError as exc:
            raise ValueError(f"prediction does not contain horizon {horizon}") from exc
