"""Joint Belief Predictive Rollout (JBPR)."""
from __future__ import annotations

from math import isfinite
from typing import Sequence

import numpy as np

from .motion import legal_cell, legal_transition, propose_joint_moves, resolve_joint_moves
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
        initial_states = belief.sample(n_samples, rng)
        for state in initial_states:
            if len(set(state)) != belief.agent_count:
                raise ValueError("joint posterior contains duplicate UAV positions")
            if any(not legal_cell(self.buildings, point) for point in state):
                raise ValueError("joint posterior contains a blocked or out-of-map position")

        pairs = [
            (i, j)
            for i in range(belief.agent_count)
            for j in range(i + 1, belief.agent_count)
        ]
        first_conflict: dict[AgentPair, list[int | None]] = {
            pair: [None] * n_samples for pair in pairs
        }
        conflict_event_steps = {
            pair: [[] for _ in range(n_samples)] for pair in pairs
        }
        first_pair_intervention: dict[AgentPair, list[int | None]] = {
            pair: [None] * n_samples for pair in pairs
        }
        pair_intervention_event_steps = {
            pair: [[] for _ in range(n_samples)] for pair in pairs
        }
        conflict_events_by_step = np.zeros(horizon, dtype=float)
        interventions_by_step = np.zeros(horizon, dtype=float)
        fleet_conflict_first: list[int | None] = [None] * n_samples
        fleet_intervention_first: list[int | None] = [None] * n_samples

        for sample_index, initial in enumerate(initial_states):
            state = tuple(initial)
            for step in range(1, horizon + 1):
                references = [paths[i][step] for i in range(belief.agent_count)]
                step_holds = [holds[step - 1][i] for i in range(belief.agent_count)]
                proposals = propose_joint_moves(
                    self.buildings,
                    state,
                    references,
                    step_holds,
                    self.deviation_probability,
                    rng,
                )
                outcome = resolve_joint_moves(self.buildings, state, proposals, step)
                pre_filter_events = [
                    event for event in outcome.events
                    if event.kind != "safety_filter_intervention"
                ]
                conflict_events_by_step[step - 1] += len(pre_filter_events)
                interventions_by_step[step - 1] += len(outcome.intervention_agents)
                if pre_filter_events and fleet_conflict_first[sample_index] is None:
                    fleet_conflict_first[sample_index] = step
                if outcome.intervention_agents and fleet_intervention_first[sample_index] is None:
                    fleet_intervention_first[sample_index] = step
                for event in pre_filter_events:
                    pair = event.agents
                    if first_conflict[pair][sample_index] is None:
                        first_conflict[pair][sample_index] = step
                    conflict_event_steps[pair][sample_index].append(step)
                for pair in outcome.intervention_pairs:
                    if first_pair_intervention[pair][sample_index] is None:
                        first_pair_intervention[pair][sample_index] = step
                    pair_intervention_event_steps[pair][sample_index].append(step)
                state = outcome.positions

        horizon_results: dict[int, HorizonRisk] = {}
        for prefix in range(1, horizon + 1):
            pair_results = {}
            for pair in pairs:
                first = first_conflict[pair]
                occurred = [time for time in first if time is not None and time <= prefix]
                intervention_first = first_pair_intervention[pair]
                pair_intervention_probability = sum(
                    time is not None and time <= prefix for time in intervention_first
                ) / n_samples
                expected_pair_events = sum(
                    sum(time <= prefix for time in event_steps)
                    for event_steps in conflict_event_steps[pair]
                ) / n_samples
                expected_pair_interventions = sum(
                    sum(time <= prefix for time in event_steps)
                    for event_steps in pair_intervention_event_steps[pair]
                ) / n_samples
                pair_results[pair] = PairRisk(
                    agents=pair,
                    conflict_probability=len(occurred) / n_samples,
                    intervention_probability=pair_intervention_probability,
                    expected_conflict_events=float(expected_pair_events),
                    mean_first_conflict_step=float(np.mean(occurred)) if occurred else None,
                    expected_pair_interventions=float(expected_pair_interventions),
                )
            fleet_conflicts = sum(
                time is not None and time <= prefix for time in fleet_conflict_first
            )
            fleet_interventions = sum(
                time is not None and time <= prefix for time in fleet_intervention_first
            )
            horizon_results[prefix] = HorizonRisk(
                horizon=prefix,
                fleet_conflict_probability=fleet_conflicts / n_samples,
                fleet_intervention_probability=fleet_interventions / n_samples,
                expected_interventions=float(np.sum(interventions_by_step[:prefix])) / n_samples,
                expected_conflict_events=float(np.sum(conflict_events_by_step[:prefix])) / n_samples,
                pair_risks=pair_results,
            )

        return RolloutResult(
            samples=n_samples,
            max_horizon=horizon,
            horizons=horizon_results,
            seed=run_seed,
            deviation_probability=self.deviation_probability,
        )

    @staticmethod
    def _prepare_holds(paths, horizon, explicit_holds, release_mask):
        n_agents = len(paths)
        releases = [False] * n_agents if release_mask is None else list(release_mask)
        if len(releases) != n_agents:
            raise ValueError("release_mask must contain one flag per agent")
        if explicit_holds is None:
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
