"""Joint Belief Predictive Rollout (JBPR)."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from math import isfinite
from typing import Sequence

import numpy as np

from .motion import legal_cell, legal_transition, propose_joint_moves, reference_projection, resolve_joint_moves
from .types import AgentPair, HorizonRisk, JointBelief, PairRisk, RolloutResult, as_point


class JointBeliefPredictor:
    """Roll out full joint posterior samples through the RCSR execution model.

    Reported conflict risk is the trajectory-level probability of at least one
    pre-filter vertex conflict, edge swap, occupied-vertex entry, or diagonal
    crossing in a prefix. Safety-filter interventions are reported separately.
    """

    def __init__(
        self,
        buildings: np.ndarray,
        deviation_probability: float = 0.25,
        samples: int = 2048,
        seed: int = 9173,
    ):
        graph = np.asarray(buildings, dtype=bool)
        if graph.ndim != 2 or not graph.size:
            raise ValueError("buildings must be a nonempty two-dimensional map")
        if not isfinite(deviation_probability) or not 0.0 <= deviation_probability <= 1.0:
            raise ValueError("deviation_probability must lie in [0, 1]")
        if samples < 1 or int(samples) != samples:
            raise ValueError("samples must be a positive integer")
        if seed < 0 or int(seed) != seed:
            raise ValueError("seed must be a nonnegative integer")
        self.buildings = graph.copy()
        self.buildings.flags.writeable = False
        self.deviation_probability = float(deviation_probability)
        self.samples = int(samples)
        self.seed = int(seed)

    def predict(
        self,
        belief: JointBelief,
        candidate_paths: Sequence[Sequence[Sequence[int]]],
        horizon: int | None = None,
        *,
        explicit_holds: Sequence[Sequence[bool]] | None = None,
        release_mask: Sequence[bool] | None = None,
        samples: int | None = None,
        seed: int | None = None,
    ) -> RolloutResult:
        paths = tuple(tuple(as_point(point) for point in path) for path in candidate_paths)
        if len(paths) != belief.agent_count:
            raise ValueError("one candidate path is required per belief agent")
        if any(len(path) < 2 for path in paths):
            raise ValueError("each candidate path must contain at least one transition")
        max_available = min(len(path) for path in paths) - 1
        horizon = max_available if horizon is None else int(horizon)
        if horizon < 1 or horizon > max_available:
            raise ValueError("horizon must fit every candidate path")
        for path in paths:
            if any(not legal_cell(self.buildings, point) for point in path):
                raise ValueError("candidate path contains a blocked or out-of-map waypoint")
            if any(
                not legal_transition(self.buildings, left, right)
                for left, right in zip(path, path[1:])
            ):
                raise ValueError("candidate path contains an illegal graph transition")

        n_samples = self.samples if samples is None else int(samples)
        run_seed = self.seed if seed is None else int(seed)
        if n_samples < 1 or run_seed < 0:
            raise ValueError("samples must be positive and seed nonnegative")
        holds = self._prepare_holds(paths, horizon, explicit_holds, release_mask)
        rng = np.random.default_rng(run_seed)
        self._validate_support(belief)
        initial_states = belief.sample(n_samples, rng)
        # One stream per trajectory keeps a shorter request on the same tape
        # as the corresponding prefix of a longer request.
        trajectory_seeds = rng.integers(0, 2**63, size=n_samples, dtype=np.int64)
        references = tuple(zip(*(path[1 : horizon + 1] for path in paths)))

        @lru_cache(maxsize=32768)
        def project(position, reference):
            return reference_projection(self.buildings, position, reference)

        pairs = [
            (i, j)
            for i in range(belief.agent_count)
            for j in range(i + 1, belief.agent_count)
        ]
        first_conflict = [Counter() for _ in range(horizon)]
        conflict_events = [Counter() for _ in range(horizon)]
        first_pair_intervention = [Counter() for _ in range(horizon)]
        pair_interventions = [Counter() for _ in range(horizon)]
        fleet_conflicts = [0] * horizon
        fleet_interventions = [0] * horizon
        intervention_counts = [0] * horizon

        for initial, trajectory_seed in zip(initial_states, trajectory_seeds):
            state = initial
            tape = np.random.default_rng(trajectory_seed)
            seen_conflicts: set[AgentPair] = set()
            seen_interventions: set[AgentPair] = set()
            fleet_intervened = False
            for t, (refs, step_holds) in enumerate(zip(references, holds)):
                proposals = propose_joint_moves(
                    self.buildings, state, refs, step_holds,
                    self.deviation_probability, tape, project=project,
                )
                outcome = resolve_joint_moves(self.buildings, state, proposals, t + 1)
                conflicts = {
                    event.agents for event in outcome.events
                    if event.kind != "safety_filter_intervention"
                }
                if conflicts and not seen_conflicts:
                    fleet_conflicts[t] += 1
                conflict_events[t].update(conflicts)
                first_conflict[t].update(conflicts - seen_conflicts)
                seen_conflicts.update(conflicts)

                if outcome.intervention_agents and not fleet_intervened:
                    fleet_interventions[t] += 1
                    fleet_intervened = True
                intervention_counts[t] += len(outcome.intervention_agents)
                pair_interventions[t].update(outcome.intervention_pairs)
                first_pair_intervention[t].update(outcome.intervention_pairs - seen_interventions)
                seen_interventions.update(outcome.intervention_pairs)
                state = outcome.positions

        horizon_results: dict[int, HorizonRisk] = {}
        cumulative_conflicts: Counter[AgentPair] = Counter()
        cumulative_events: Counter[AgentPair] = Counter()
        cumulative_pair_interventions: Counter[AgentPair] = Counter()
        cumulative_pair_intervention_steps: Counter[AgentPair] = Counter()
        first_step_sums: Counter[AgentPair] = Counter()
        fleet_first_count = fleet_intervention_count = total_interventions = total_events = 0
        for t in range(horizon):
            prefix = t + 1
            fleet_first_count += fleet_conflicts[t]
            fleet_intervention_count += fleet_interventions[t]
            total_interventions += intervention_counts[t]
            total_events += sum(conflict_events[t].values())
            cumulative_conflicts.update(first_conflict[t])
            cumulative_events.update(conflict_events[t])
            cumulative_pair_interventions.update(first_pair_intervention[t])
            cumulative_pair_intervention_steps.update(pair_interventions[t])
            for pair, count in first_conflict[t].items():
                first_step_sums[pair] += prefix * count
            pair_results = {}
            for pair in pairs:
                count = cumulative_conflicts[pair]
                pair_results[pair] = PairRisk(
                    agents=pair,
                    conflict_probability=count / n_samples,
                    intervention_probability=cumulative_pair_interventions[pair] / n_samples,
                    expected_conflict_events=cumulative_events[pair] / n_samples,
                    mean_first_conflict_step=first_step_sums[pair] / count if count else None,
                    expected_pair_interventions=cumulative_pair_intervention_steps[pair] / n_samples,
                )
            horizon_results[prefix] = HorizonRisk(
                horizon=prefix,
                fleet_conflict_probability=fleet_first_count / n_samples,
                fleet_intervention_probability=fleet_intervention_count / n_samples,
                expected_interventions=total_interventions / n_samples,
                expected_conflict_events=total_events / n_samples,
                pair_risks=pair_results,
            )

        return RolloutResult(
            samples=n_samples,
            max_horizon=horizon,
            horizons=horizon_results,
            seed=run_seed,
            deviation_probability=self.deviation_probability,
        )

    def _validate_support(self, belief: JointBelief) -> None:
        cells = {point for factor in belief.factors for state, _ in factor.states for point in state}
        if any(not legal_cell(self.buildings, point) for point in cells):
            raise ValueError("joint posterior contains a blocked or out-of-map position")

    @staticmethod
    def _prepare_holds(paths, horizon, explicit_holds, release_mask):
        n_agents = len(paths)
        releases = [False] * n_agents if release_mask is None else list(release_mask)
        if len(releases) != n_agents:
            raise ValueError("release_mask must contain one flag per agent")
        if explicit_holds is None:
            # A repair can turn a formerly all-wait plan into a moving path.
            releases = [release and all(point == path[0] for point in path)
                        for release, path in zip(releases, paths)]
            return tuple(
                tuple(
                    bool(paths[i][step] == paths[i][step - 1] and not releases[i])
                    for i in range(n_agents)
                )
                for step in range(1, horizon + 1)
            )
        if len(explicit_holds) != horizon or any(len(row) != n_agents for row in explicit_holds):
            raise ValueError("explicit_holds must have shape (horizon, agent_count)")
        return tuple(
            tuple(bool(explicit_holds[t][i]) and not releases[i] for i in range(n_agents))
            for t in range(horizon)
        )
