"""Reusable dynamics-aware BPC planning cycle.

Task-conditioned RCSR joint belief supplies discrete risk and task progress.
A separate causal position/velocity particle belief supplies actuator risk.
Both evaluate identical reference and explicit-hold commands. The controller
reports model-budget infeasibility instead of labelling a one-step fallback safe.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np

from .continuous_risk import (
    ContinuousForecast, ContinuousRiskPredictor, DelayedTelemetry, DynamicsBelief,
    DynamicsConfig, IssuedCommand, reconstruct_dynamics,
)
from .progress_repair import (
    PrefixScore, ProgressRepairConfig, ProgressRepairResult, repair_progress_prefix,
)
from .short_horizon import FirstStepRisk, choose_first_holds
from .short_repair import repair_first_prefix
from .types import JointBelief, Point


@dataclass(frozen=True)
class DynamicsAwareConfig:
    repair: ProgressRepairConfig = field(default_factory=ProgressRepairConfig)
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    dynamics_samples: int = 32
    progress_samples: int = 32
    use_continuous_risk: bool = True
    use_a5_seed: bool = True

    def __post_init__(self):
        for value in (self.dynamics_samples, self.progress_samples):
            if int(value) != value or value < 1:
                raise ValueError("particle counts must be positive integers")


@dataclass(frozen=True)
class DynamicsAwarePlanResult:
    paths: tuple[tuple[Point, ...], ...]
    issued_holds: tuple[tuple[bool, ...], ...]
    selected_horizon: int
    feasible: bool
    discrete_risks: Mapping[int, float]
    continuous_forecast: ContinuousForecast | None
    repair: ProgressRepairResult
    rhcr_fallback: bool
    diagnostics: Mapping

    def command_references(self):
        """Step-major references paired exactly with ``issued_holds``."""
        return tuple(tuple(path[t] for path in self.paths)
                     for t in range(1, self.selected_horizon + 1))


class DynamicsAwareBPCController:
    """Joint prefix search with task progress, inertia and causal telemetry.

    Existing ``BPCController`` and the frozen A0--A5 experiment remain intact.
    A caller can use ``plan_cycle`` around RHCR or ``refine_paths`` when it owns
    the nominal planning stage. Commands must be recorded with their zero-based
    execution start step, and telemetry uses that same clock.
    """

    def __init__(self, predictor, config: DynamicsAwareConfig | None = None):
        self.predictor = predictor
        self.config = config or DynamicsAwareConfig()

    def plan_cycle(self, *, buildings, starts, goals, belief, rhcr_planner,
                   telemetry=None, commands=(), now=0, local_planner=None,
                   assigned=(), wait_ages=None):
        if not np.array_equal(self.predictor.buildings, np.asarray(buildings, bool)):
            raise ValueError("RHCR and prediction maps differ")
        paths = rhcr_planner.plan(buildings, list(starts), list(goals))
        return self.refine_paths(
            paths=paths, starts=starts, goals=goals, belief=belief,
            telemetry=telemetry, commands=commands, now=now,
            local_planner=local_planner, assigned=assigned, wait_ages=wait_ages,
            planner_fallback=bool(getattr(rhcr_planner, "last_plan_fallback", False)),
            forbid_following=bool(getattr(rhcr_planner, "forbid_following", False)),
        )

    def refine_paths(self, *, paths, starts, goals, belief: JointBelief,
                     telemetry: DelayedTelemetry | None = None,
                     commands: Sequence[IssuedCommand] = (), now=0,
                     dynamics_belief: DynamicsBelief | None = None,
                     local_planner=None, assigned=(), wait_ages=None,
                     planner_fallback=False, forbid_following=False):
        from .progress_rollout import JointProgressEvaluator

        cfg = self.config
        paths = tuple(tuple(tuple(p) for p in path) for path in paths)
        if not paths or any(len(path) < 2 for path in paths):
            raise ValueError("one executable path per UAV is required")
        if len(paths) != belief.agent_count:
            raise ValueError("path count differs from joint belief")
        available = min(map(len, paths)) - 1
        horizon = max(h for h in cfg.repair.horizons if h <= available)
        holds = self.predictor._prepare_holds(paths, horizon, None, None)
        model = FirstStepRisk(self.predictor, belief, goals,
                              seed=self.predictor.seed, samples=self.predictor.samples)
        progress_model = JointProgressEvaluator(
            self.predictor, belief, goals, samples=cfg.progress_samples,
            seed=self.predictor.seed,
        )
        physical_model = None
        if cfg.use_continuous_risk:
            if dynamics_belief is None:
                if telemetry is None:
                    raise ValueError("dynamics-aware control requires delayed position/velocity telemetry")
                dynamics_belief = reconstruct_dynamics(
                    self.predictor.buildings, telemetry, commands, now,
                    samples=cfg.dynamics_samples,
                    deviation_probability=self.predictor.deviation_probability,
                    seed=self.predictor.seed + int(now), config=cfg.dynamics,
                )
            if dynamics_belief.current_step != now or dynamics_belief.agent_count != belief.agent_count:
                raise ValueError("physical belief timestamp or fleet size differs from this planning cycle")
            physical_model = ContinuousRiskPredictor(
                self.predictor.buildings, dynamics_belief, goals,
                seed=self.predictor.seed,
                deviation_probability=self.predictor.deviation_probability,
                config=cfg.dynamics,
            )

        # Full cached scores are retained even when commitment only uses 1/2/4.
        cache = {}

        def evaluate(candidate, candidate_holds):
            key = candidate, candidate_holds
            if key in cache:
                return cache[key][0]
            rollout = self.predictor.predict(
                belief, candidate, horizon=horizon, explicit_holds=candidate_holds,
            )
            empirical_first = rollout.at(1).fleet_conflict_probability
            first = model.evaluate(tuple(p[1] for p in candidate), candidate_holds[0])[0]
            progress = progress_model.evaluate(candidate, candidate_holds, horizon)
            physical = physical_model.evaluate(candidate, candidate_holds, horizon) if physical_model else None
            scores = {}
            for h in range(1, horizon + 1):
                discrete = rollout.at(h)
                conditional = ((discrete.fleet_conflict_probability - empirical_first) / (1 - empirical_first)
                               if empirical_first < 1 else float(h > 1))
                risk = first + (1 - first) * conditional
                p = progress[h]
                c = physical.at(h) if physical else None
                pair_risks = {pair: value.conflict_probability
                              for pair, value in discrete.pair_risks.items()
                              if value.conflict_probability > 0}
                agent_risk = [0.] * belief.agent_count
                for pair, value in pair_risks.items():
                    for i in pair:
                        agent_risk[i] = max(agent_risk[i], value)
                if c:
                    for i, value in enumerate(c.agent_risk):
                        agent_risk[i] = max(agent_risk[i], value)
                    for pair, value in c.pair_risks.items():
                        pair_risks[pair] = max(pair_risks.get(pair, 0.), value)
                scores[h] = PrefixScore(
                    horizon=h, discrete_risk=float(risk),
                    continuous_risk=c.unsafe_probability if c else 0.,
                    progress=p.progress, expected_waits=p.expected_waits,
                    smoothness=c.smoothness if c else p.smoothness,
                    # Close is a monotone union including contacts. A prefix's
                    # close-but-no-contact subset is not monotone and is not used.
                    near_risk=c.close_probability if c else 0.,
                    per_agent_progress=p.per_agent_progress,
                    agent_risk=tuple(agent_risk), pair_risks=pair_risks,
                    continuous_agent_risk=c.agent_risk if c else (),
                )
            cache[key] = (scores, physical)
            return scores

        # Emergency commands compete on the same model, rather than assuming
        # an explicit hold resets velocity. Evaluate them before the bounded
        # geometric search so progress guards cannot hide a feasible recovery.
        stop = ((True,) * belief.agent_count, *holds[1:])
        seeds = [(paths, stop)] if not planner_fallback else []
        seed_attempts = 0
        if cfg.use_a5_seed and not planner_fallback:
            seed_paths = paths
            if local_planner is not None:
                warm = repair_first_prefix(
                    self.predictor, belief, paths, starts, goals, local_planner,
                    model, budget=cfg.repair.discrete_budget,
                    forbid_following=forbid_following,
                )
                seed_paths, seed_attempts = warm.paths, warm.attempted_components
            seed_holds = self.predictor._prepare_holds(seed_paths, horizon, None, None)
            recover = [i for i in assigned if all(p == seed_paths[i][0] for p in seed_paths[i])]
            first_holds, _, _ = choose_first_holds(
                model, tuple(p[1] for p in seed_paths), seed_holds[0],
                cfg.repair.discrete_budget, recover,
            )
            guarded_seed = (first_holds, *seed_holds[1:])
            seeds.append((seed_paths, guarded_seed))
            if physical_model:
                # Preserve capacity for physical hazards even when many strong
                # discrete pair causes would occupy every local-repair slot.
                first_physical = physical_model.evaluate(seed_paths, guarded_seed, horizon).at(1)
                physical_ids = sorted(
                    (i for i, risk in enumerate(first_physical.agent_risk) if risk > 0),
                    key=lambda i: (-first_physical.agent_risk[i], i),
                )
                groups = [(i,) for i in physical_ids[:2]]
                if len(physical_ids) > 1:
                    groups.append(tuple(physical_ids))
                for group in groups:
                    braking = tuple(value or i in group for i, value in enumerate(guarded_seed[0]))
                    seeds.append((seed_paths, (braking, *guarded_seed[1:])))
            original_first, _, _ = choose_first_holds(
                model, tuple(p[1] for p in paths), holds[0], cfg.repair.discrete_budget,
                [i for i in assigned if all(p == paths[i][0] for p in paths[i])],
            )
            seeds.append((paths, (original_first, *holds[1:])))

        repair_config = cfg.repair
        if planner_fallback:
            # Keep RHCR's explicit hold fallback; report its physical risk.
            repair_config = replace(repair_config, max_rounds=0)
            seeds = []
        result = repair_progress_prefix(
            paths, starts, goals, self.predictor.buildings, evaluate,
            config=repair_config, planner=local_planner,
            wait_ages=wait_ages, forbid_following=forbid_following,
            initial_holds=holds, seed_candidates=seeds,
        )
        full_scores, forecast = cache[(result.paths, result.holds)]
        selected = result.selected_horizon
        return DynamicsAwarePlanResult(
            result.paths, result.issued_holds, selected, result.feasible,
            {h: score.discrete_risk for h, score in full_scores.items()},
            forecast, result, bool(planner_fallback),
            {"candidate_evaluations": result.evaluations,
             "a5_seed_attempts": seed_attempts,
             "physical_candidate_evaluations": physical_model.evaluations if physical_model else 0,
             "model_budget_feasible": result.feasible,
             "telemetry_age": dynamics_belief.telemetry_age if physical_model else None,
             "dynamics_samples": dynamics_belief.samples if physical_model else 0,
             "progress_samples": cfg.progress_samples,
             "selected_progress": full_scores[selected].progress,
             "continuous_risk": full_scores[selected].continuous_risk,
             "close_risk": full_scores[selected].near_risk,
             "fallback_reason": None if result.feasible else "no_evaluated_prefix_meets_both_budgets"},
        )
