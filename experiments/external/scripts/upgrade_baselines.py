"""Frozen comparison policies for the dynamics-aware upgrade.

RCSR is the complete control configuration used by upstream main_runner.py,
not the nominal-reference A0 ablation. A5 is the 2026-12-02 frozen algorithm;
the original formal experiment and its definitions are intentionally unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np

from bpc_rhcr.short_horizon import FirstStepRisk, choose_first_holds
from bpc_rhcr.short_repair import repair_first_prefix


RCSR_REVISION = "046e98c34411e0ff864ccdfa29079e79ceafe3e8"
A5_REVISION = "2177a2a4413222617b9ad205910874325b09abc9"


def forecast_commands(predictor, belief, references, holds, *, samples=None, seed=None):
    """Audited pre-filter risk for explicit tracker references, including jumps.

    A forward reference is a tracker input, not a graph edge. Consequently this
    routine validates waypoint cells and uses one-step reference projection;
    it does not pretend that two nonadjacent references form a nominal path.
    The sampling and per-trajectory streams match JointBeliefPredictor exactly.
    Baseline callers should exclude this observational forecast from timing.
    """
    from bpc_rhcr.motion import legal_cell, propose_joint_moves, reference_projection, resolve_joint_moves
    from bpc_rhcr.types import as_point

    references = tuple(tuple(as_point(point) for point in row) for row in references)
    holds = tuple(tuple(bool(value) for value in row) for row in holds)
    horizon = len(references)
    if not horizon or len(holds) != horizon or any(
            len(row) != belief.agent_count for row in (*references, *holds)):
        raise ValueError("references and holds must have shape (horizon, fleet)")
    if any(not legal_cell(predictor.buildings, point) for row in references for point in row):
        raise ValueError("reference contains a blocked or out-of-map waypoint")
    samples = predictor.samples if samples is None else samples
    seed = predictor.seed if seed is None else seed
    if int(samples) != samples or samples < 1 or int(seed) != seed or seed < 0:
        raise ValueError("samples must be positive and seed nonnegative integers")
    predictor._validate_support(belief)
    rng = np.random.default_rng(int(seed))
    states = belief.sample(int(samples), rng)
    trajectory_seeds = rng.integers(0, 2**63, size=int(samples), dtype=np.int64)
    project = lru_cache(maxsize=32768)(lambda point, ref: reference_projection(predictor.buildings, point, ref))
    first_events = np.zeros(horizon, dtype=np.int64)
    for state, trajectory_seed in zip(states, trajectory_seeds):
        tape = np.random.default_rng(trajectory_seed)
        seen = False
        for t, (refs, step_holds) in enumerate(zip(references, holds)):
            proposals = propose_joint_moves(predictor.buildings, state, refs, step_holds,
                                            predictor.deviation_probability, tape, project=project)
            outcome = resolve_joint_moves(predictor.buildings, state, proposals, t + 1)
            if not seen and any(event.kind != "safety_filter_intervention" for event in outcome.events):
                first_events[t] += 1
                seen = True
            state = outcome.positions
    return {t + 1: float(value / samples) for t, value in enumerate(np.cumsum(first_events))}


@dataclass(frozen=True)
class BaselineDecision:
    indices: tuple
    holds: tuple
    references: tuple
    release: tuple
    diagnostics: Mapping

    @property
    def selected_horizon(self):
        return len(self.indices)


class RCSRBaselineCommands:
    """Original goal release and support-separated forward reference policy.

    Inputs are causal marginal beliefs from TaskHistoryComponentEstimator and
    the original nominal RHCR paths. The runner must preserve those paths in
    the command ledger: a selected reference index can exceed the step index.
    This policy applies to the synchronized discrete tracker. Physical replay
    remains a separate actuator evaluation with the same filtered endpoints.
    """

    def __init__(self, buildings, hold_probability=.25):
        from urban_lifelong_planning.belief_reference_control import SeparatedForwardReferenceControl

        self.reference_control = SeparatedForwardReferenceControl(buildings, hold_probability)

    def choose(self, beliefs: Sequence[Mapping], goals, paths, assigned, *,
               failed=False, planner_fallback=False, horizon=2):
        from urban_lifelong_planning.belief_goal_release import goal_release_mask

        paths = tuple(tuple(path) for path in paths)
        fleet = len(paths)
        if horizon < 1 or int(horizon) != horizon:
            raise ValueError("horizon must be a positive integer")
        if len(beliefs) != fleet or len(goals) != fleet or not fleet:
            raise ValueError("one causal belief and goal are required per path")
        effective = 1 if failed else int(horizon)
        if any(len(path) <= effective for path in paths):
            raise ValueError("paths must contain the complete issued prefix")
        assigned = set(assigned)
        release = [False] * fleet
        indices = [[j] * fleet for j in range(1, effective + 1)]
        diagnostics = {}
        if not failed and not planner_fallback:
            release = goal_release_mask(beliefs, goals, paths, assigned, effective)
            indices, _, diagnostics = self.reference_control.choose(
                beliefs, goals, paths, assigned, release, effective)
        # Exactly the upstream execution contract: hold is based on nominal
        # time j, never on whether a forward selected reference repeats.
        holds = tuple(tuple(bool(failed or (paths[i][j] == paths[i][j - 1]
                                            and not release[i]))
                            for i in range(fleet))
                      for j in range(1, effective + 1))
        indices = tuple(tuple(row) for row in indices)
        references = tuple(tuple(paths[i][row[i]] for i in range(fleet))
                           for row in indices)
        return BaselineDecision(indices, holds, references, tuple(release), {
            **diagnostics, "goal_release_agent_count": sum(release),
            "effective_reference_controller": "support_separated_forward_v1",
            "upstream_revision": RCSR_REVISION,
        })


@dataclass(frozen=True)
class FrozenA5Decision:
    paths: tuple
    holds: tuple
    risks: Mapping[int, float]
    selected_horizon: int
    raw_first_risk: float
    repaired_first_risk: float | None
    accepted: tuple
    attempts: int
    reasons: Mapping
    prior_holds: tuple

    @property
    def indices(self):
        return tuple((j,) * len(self.paths) for j in range(1, self.selected_horizon + 1))

    @property
    def references(self):
        return tuple(tuple(path[j] for path in self.paths)
                     for j in range(1, self.selected_horizon + 1))


def frozen_a5_decision(predictor, belief, paths, starts, goals, local_planner, *,
                       assigned=(), failed=False, planner_fallback=False,
                       samples=None):
    """Extract the frozen A5 planning block without changing its policy.

    The risk budget remains 0.05 and candidate commitments remain 1/2/4. This
    helper is a baseline, not a configurable alternative to the new algorithm.
    Failed-plan risk zero reproduces the historical discrete explicit-hold
    convention and is not a physical collision certificate.
    """
    from collections import Counter

    paths = tuple(tuple(path) for path in paths)
    samples = predictor.samples if samples is None else samples
    budget = .05
    horizon = min(8, len(paths[0]) - 1)
    prior_holds = predictor._prepare_holds(paths, horizon, None, None)
    model = (None if failed else FirstStepRisk(
        predictor, belief, goals, seed=predictor.seed, samples=samples))
    raw = 0. if failed else model.evaluate(tuple(path[1] for path in paths), prior_holds[0])[0]
    accepted, reasons, attempts = (), Counter(), 0
    if not failed:
        result = repair_first_prefix(predictor, belief, paths, starts, goals, local_planner, model)
        paths = result.paths
        accepted, attempts = result.accepted, result.attempted_components
        reasons.update(result.reasons)
    analyze = min(horizon, 4)
    holds = predictor._prepare_holds(paths, analyze, None, None)
    repaired = model.evaluate(tuple(path[1] for path in paths), holds[0])[0] if model else None
    if not failed and not planner_fallback:
        recover = [i for i in assigned if all(point == paths[i][0] for point in paths[i])]
        first, _, _ = choose_first_holds(
            model, tuple(path[1] for path in paths), holds[0], budget, recover)
        holds = (first, *holds[1:])
    if failed:
        selected, risks = min(2, horizon), {1: 0.}
    else:
        rollout = predictor.predict(belief, paths, horizon=analyze, explicit_holds=holds)
        risks = {h: rollout.at(h).fleet_conflict_probability for h in range(1, analyze + 1)}
        empirical_first = risks[1]
        first = model.evaluate(tuple(path[1] for path in paths), holds[0])[0]
        for h in risks:
            conditional = ((risks[h] - empirical_first) / (1 - empirical_first)
                           if empirical_first < 1 else float(h > 1))
            risks[h] = first + (1 - first) * conditional
        selected = max((h for h in (1, 2, 4) if h in risks and risks[h] <= budget), default=1)
    return FrozenA5Decision(paths, holds, risks, selected, raw, repaired,
                            tuple(accepted), attempts, dict(reasons), prior_holds)
