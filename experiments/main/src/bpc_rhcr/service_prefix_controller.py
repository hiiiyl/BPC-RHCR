"""Fixed-horizon service comparison of executable RCSR reference commands."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain
from math import isfinite
from typing import Mapping

import numpy as np

from .continuous_risk import ContinuousForecast, ContinuousRiskPredictor, DynamicsConfig, reconstruct_dynamics
from .prefix_components import PartitionedPhysicalForecast
from .service_prefix_evaluator import ServicePrefixEvaluator


@dataclass(frozen=True)
class ServicePrefixConfig:
    samples: int = 128
    dynamics_samples: int = 32
    seed: int = 9173
    deviation_probability: float = .25
    discrete_budget: float = .25
    continuous_budget: float = .05
    min_service_gain: float = .025
    min_residual_gain: float | None = None
    late_recovery: bool = False
    max_candidates: int = 10
    verify_samples: int = 0
    reuse_components: bool = True
    use_residual_scoring: bool = True
    prioritize_service_time: bool = True
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)

    def __post_init__(self):
        integers = (self.samples, self.dynamics_samples, self.seed, self.max_candidates, self.verify_samples)
        if any(int(value) != value for value in integers) or min(integers) < 0:
            raise ValueError("sample counts, seed and candidate budget must be nonnegative integers")
        if self.samples < 1 or self.dynamics_samples < 1:
            raise ValueError("particle counts must be positive")
        probabilities = (self.deviation_probability, self.discrete_budget, self.continuous_budget)
        if not all(0 <= value <= 1 for value in probabilities):
            raise ValueError("probabilities must lie in [0,1]")
        if not isfinite(self.min_service_gain) or self.min_service_gain < 0:
            raise ValueError("minimum service gain must be finite and nonnegative")
        if self.min_residual_gain is not None and (
            not isfinite(self.min_residual_gain) or self.min_residual_gain <= 0
        ):
            raise ValueError("minimum residual gain must be finite and positive")


@dataclass(frozen=True)
class ServicePrefixDecision:
    selected_horizon: int
    indices: tuple
    references: tuple
    holds: tuple
    discrete_risks: Mapping
    continuous_forecast: ContinuousForecast
    feasible: bool
    candidates_evaluated: int
    changed_agents: tuple[int, ...]
    diagnostics: Mapping


@dataclass(frozen=True)
class _Candidate:
    label: str
    indices: tuple
    holds: tuple
    references: tuple


def _command(paths, indices, holds, label):
    indices = tuple(tuple(row) for row in indices)
    holds = tuple(tuple(row) for row in holds)
    references = tuple(tuple(path[index] for path, index in zip(paths, row)) for row in indices)
    return _Candidate(label, indices, holds, references)


def _changed(incumbent, candidate, horizon):
    return tuple(i for i in range(len(incumbent.indices[0])) if any(
        (a[i], b[i]) != (c[i], d[i]) for a, b, c, d in zip(
            incumbent.indices[:horizon], incumbent.holds[:horizon],
            candidate.indices[:horizon], candidate.holds[:horizon],
        )
    ))


def _mean(values):
    return float(np.mean(values))


class _PartitionedSearch:
    def __init__(self, forecast):
        self.forecast = forecast
        self.resimulated_steps = 0

    def evaluate_references(self, references, holds):
        result = self.forecast.evaluate_references(references, holds)
        self.resimulated_steps += result.resimulated_steps
        return result.to_continuous()


class ServicePrefixController:
    """Select a repair only if matched particle forecasts justify the change."""

    def __init__(self, buildings, config=None, *, goal_radius=1.):
        self.buildings = np.asarray(buildings, dtype=bool).copy()
        self.buildings.flags.writeable = False
        self.config = config or ServicePrefixConfig()
        self.goal_radius = float(goal_radius)

    def _models(self, belief, goals, assigned, telemetry, commands, now, horizon):
        cfg = self.config
        # Use the same stage-one particles and indexed draws for every option.
        # The physical reconstruction has its own delayed position/velocity data.
        discrete = ServicePrefixEvaluator(
            self.buildings, belief, goals, assigned, goal_radius=self.goal_radius,
            samples=cfg.samples, seed=cfg.seed,
            deviation_probability=cfg.deviation_probability,
        )
        return discrete, self._physical(goals, telemetry, commands, now, cfg.dynamics_samples, cfg.seed, horizon)

    def _physical(self, goals, telemetry, commands, now, samples, seed, horizon=None):
        cfg = self.config
        dynamics = reconstruct_dynamics(
            self.buildings, telemetry, commands, now, samples=samples,
            deviation_probability=cfg.deviation_probability, seed=seed + now,
            config=cfg.dynamics,
        )
        if horizon is not None and cfg.reuse_components:
            partitioned = PartitionedPhysicalForecast(
                self.buildings, dynamics, goals=goals, horizon=horizon,
                seed=seed, deviation_probability=cfg.deviation_probability, config=cfg.dynamics,
            )
            if len(partitioned.groups) > 1:
                return _PartitionedSearch(partitioned)
        return ContinuousRiskPredictor(
            self.buildings, dynamics, goals, seed=seed,
            deviation_probability=cfg.deviation_probability, config=cfg.dynamics,
        )

    def _prefixes(self, paths, baseline):
        h = baseline.selected_horizon
        if h not in (1, 2):
            raise ValueError("the service experiment compares one- or two-step prefixes")
        incumbent = _command(paths, baseline.indices, baseline.holds, "forward")
        if incumbent.references != tuple(tuple(row) for row in baseline.references):
            raise ValueError("incumbent references disagree with the command ledger")
        nominal = _command(
            paths, ((t,) * len(paths) for t in range(1, h + 1)),
            (tuple(path[t] == path[t - 1] for path in paths) for t in range(1, h + 1)), "nominal",
        )
        return incumbent, nominal

    def _priority(self, model, score, physical, *, recovery):
        if self.config.prioritize_service_time:
            ceiling = model.optimistic_agent_service(score.horizon)
            realized = (score.horizon + 1 - score.first_service).mean(axis=0)
        else:
            ceiling = model.optimistic_agent_completions(score.horizon)
            realized = (score.first_service <= score.horizon).mean(axis=0)
        headroom = ceiling - realized
        affected = np.asarray(physical.agent_risk) + score.agent_interventions
        residual_headroom = (score.agent_residual - model.optimistic_agent_residual(score.horizon)
                             if self._residual_threshold() is not None else np.zeros_like(headroom))
        agents = [i for i in range(len(headroom))
                  if headroom[i] > 1e-12 or residual_headroom[i] > 1e-12 or recovery and affected[i] > 0]
        return sorted(agents, key=lambda i: (
            -affected[i] if recovery else -headroom[i], -headroom[i], -residual_headroom[i], i,
        ))

    def _edits(self, paths, incumbent, nominal, agents, *, brake_only=False, late=False):
        h = len(incumbent.indices)

        def modify(i, target_indices, target_holds, label):
            ix = tuple(tuple(target_indices[t] if j == i else index for j, index in enumerate(row))
                       for t, row in enumerate(incumbent.indices))
            flags = tuple(tuple(target_holds[t] if j == i else flag for j, flag in enumerate(row))
                          for t, row in enumerate(incumbent.holds))
            return _command(paths, ix, flags, f"{label}:{i}")

        if late and h == 2:
            for i in agents:
                existing = tuple(row[i] for row in incumbent.indices)
                held = tuple(row[i] for row in incumbent.holds)
                yield modify(i, existing, (held[0], True), "late_brake")
                if not brake_only:
                    yield modify(i, (existing[0], nominal.indices[1][i]),
                                 (held[0], nominal.holds[1][i]), "late_nominal")
        for i in agents:
            existing = tuple(row[i] for row in incumbent.indices)
            held = tuple(row[i] for row in incumbent.holds)
            yield modify(i, existing, (True, *held[1:]), "brake")
            if not brake_only:
                if any(held):
                    yield modify(i, existing, (False,) * h, "release")
                yield modify(i, tuple(row[i] for row in nominal.indices),
                             tuple(row[i] for row in nominal.holds), "nominal")
                for offset in (1, 2):
                    forward = tuple(min(t + offset, len(paths[i]) - 1) for t in existing)
                    yield modify(i, forward, (False,) * h, "advance")

    def _feasible(self, discrete, physical, horizon):
        cfg = self.config
        return (discrete.discrete_risks[horizon] <= cfg.discrete_budget + 1e-12
                and physical.at(horizon).unsafe_probability <= cfg.continuous_budget + 1e-12)

    def _residual_threshold(self):
        cfg = self.config
        return cfg.min_residual_gain if cfg.use_residual_scoring else None

    def _objective_value(self, score):
        return score.service_value if self.config.prioritize_service_time else score.completed

    @staticmethod
    def _priority_key(discrete, physical, horizon):
        risk = physical.at(horizon)
        return (risk.unsafe_probability, risk.contact_probability,
                discrete.discrete_risks[horizon])

    def plan(self, *, belief, paths, goals, assigned, baseline, telemetry, commands, now,
             planner_fallback=False, guard_only=False):
        cfg = self.config
        incumbent, nominal = self._prefixes(paths, baseline)
        h = len(incumbent.indices)
        discrete, physical = self._models(belief, goals, assigned, telemetry, commands, now, h)
        before = discrete.evaluate(incumbent.references, incumbent.holds)
        initial_physical = physical.evaluate_references(incumbent.references, incumbent.holds)
        safe_before = self._feasible(before, initial_physical, h)
        chosen = incumbent, before, initial_physical
        short = chosen
        base_service = _mean(self._objective_value(before))
        upper = (discrete.optimistic_service_upper(h) if cfg.prioritize_service_time
                 else float(discrete.optimistic_agent_completions(h).sum()))
        gain_ceiling = upper - base_service
        considered = checked = 0
        used = {(incumbent.references, incumbent.holds)}

        residual_threshold = self._residual_threshold()
        residual_lower = (float(discrete.optimistic_agent_residual(h).sum()) if residual_threshold is not None else 0.)
        residual_headroom = residual_threshold is not None and _mean(before.residual) - residual_lower >= residual_threshold
        if not planner_fallback and (not safe_before or not guard_only and
                                     (gain_ceiling > cfg.min_service_gain or residual_headroom)):
            agents = self._priority(discrete, before, initial_physical.at(h), recovery=not safe_before)
            late = cfg.late_recovery and not safe_before and self._feasible(before, initial_physical, 1)
            edits = self._edits(paths, incumbent, nominal, agents, brake_only=guard_only, late=late)
            options = edits if safe_before or guard_only else chain((nominal,), edits)
            for option in options:
                key = option.references, option.holds
                if key in used:
                    continue
                if considered == cfg.max_candidates:
                    break
                considered += 1
                used.add(key)
                service = discrete.evaluate(*key)
                current = chosen[1]
                current_safe = self._feasible(current, chosen[2], h)
                if current_safe and (guard_only or not self._better_service(service, current)):
                    continue
                motion = physical.evaluate_references(*key)
                checked += 1
                if self._better(service, motion, short[1], short[2], 1):
                    short = option, service, motion
                if self._better(service, motion, current, chosen[2], h):
                    new_risk, old_risk = motion.at(h), initial_physical.at(h)
                    if not safe_before or self._physical_nondegrading(new_risk, old_risk):
                        chosen = option, service, motion
                        if self._feasible(service, motion, h) and (
                            guard_only or upper - _mean(self._objective_value(service)) <= cfg.min_service_gain and (
                                residual_threshold is None or
                                _mean(service.residual) - residual_lower < residual_threshold
                            )
                        ):
                            break

        selected = h
        if h > 1 and not self._feasible(chosen[1], chosen[2], h):
            # Only the issued one-step prefix is ranked when longer ones fail.
            chosen = short
            selected = 1
        candidate, service, motion = chosen
        if cfg.verify_samples:
            # Fresh independent draws evaluate the chosen prefix. If it fails,
            # verify the incumbent on a separate tape before any fallback.
            verification = self._physical(goals, telemetry, commands, now,
                                          cfg.verify_samples, cfg.seed + 100_000_007)
            motion = verification.evaluate_references(candidate.references[:selected], candidate.holds[:selected])
            if not self._feasible(service, motion, selected):
                reserve = candidate, service, motion
                if candidate != incumbent:
                    fallback = self._physical(goals, telemetry, commands, now,
                                              cfg.verify_samples, cfg.seed + 200_000_033)
                    incumbent_verification = fallback.evaluate_references(
                        incumbent.references[:selected], incumbent.holds[:selected],
                    )
                    if self._better(before, incumbent_verification, service, motion, selected):
                        reserve = incumbent, before, incumbent_verification
                if self._feasible(reserve[1], reserve[2], selected):
                    candidate, service, motion = reserve
                else:
                    selected = 1
                    if self._better(reserve[1], reserve[2], service, motion, selected):
                        candidate, service, motion = reserve
        changed = _changed(incumbent, candidate, selected)
        return ServicePrefixDecision(
            selected, candidate.indices[:selected], candidate.references[:selected],
            candidate.holds[:selected], dict(service.discrete_risks), motion,
            self._feasible(service, motion, selected), considered, changed,
            {"mode": candidate.label, "incumbent_feasible": safe_before,
             "incumbent_prefilter_probability": before.discrete_risks[1],
             "physical_components": len(physical.forecast.groups) if isinstance(physical, _PartitionedSearch) else 1,
             "recomputed_component_steps": physical.resimulated_steps if isinstance(physical, _PartitionedSearch) else None,
             "matched_horizon": h, "gain_ceiling": gain_ceiling,
             "paired_service_gain": (_mean(service.service_value - before.service_value) if selected == h
                                     else _mean(discrete.evaluate(candidate.references[:selected], candidate.holds[:selected]).service_value
                                                - discrete.evaluate(incumbent.references[:selected], incumbent.holds[:selected]).service_value)),
             "paired_residual_reduction": (_mean(before.residual - service.residual) if selected == h else None),
             "physical_alternatives_evaluated": checked, "independent_verification_samples": cfg.verify_samples},
        )

    @staticmethod
    def _physical_nondegrading(new_risk, old_risk):
        return all(getattr(new_risk, field) <= getattr(old_risk, field) + 1e-12
                   for field in ("unsafe_probability", "contact_probability",
                                 "obstacle_probability", "boundary_probability"))

    def _better(self, candidate, physical, incumbent, old_physical, horizon):
        safe = self._feasible(candidate, physical, horizon)
        old_safe = self._feasible(incumbent, old_physical, horizon)
        if safe != old_safe:
            return safe
        if not safe:
            return self._priority_key(candidate, physical, horizon) < self._priority_key(incumbent, old_physical, horizon)
        if horizon != max(candidate.discrete_risks):
            # A shortened safety fallback is ranked on the issued risk.
            return self._priority_key(candidate, physical, horizon) < self._priority_key(incumbent, old_physical, horizon)
        return self._better_service(candidate, incumbent)

    def _better_service(self, candidate, incumbent):
        cfg = self.config
        gain = _mean(self._objective_value(candidate) - self._objective_value(incumbent))
        if cfg.min_residual_gain is None:
            return gain > 0 and gain >= cfg.min_service_gain
        completions = _mean(candidate.completed - incumbent.completed)
        if completions < 0:
            return False
        if completions > 0 and completions >= cfg.min_service_gain:
            return True
        residual_threshold = self._residual_threshold()
        return (gain > 0 and gain >= cfg.min_service_gain or residual_threshold is not None and
                gain >= -1e-12 and _mean(incumbent.residual - candidate.residual) >= residual_threshold)

    def score_shadow(self, *, belief, paths, goals, assigned, baseline, telemetry, commands, now,
                     planner_fallback=False):
        """Return same-snapshot forecasts without setting any dispatch output."""
        incumbent, nominal = self._prefixes(paths, baseline)
        h = len(incumbent.indices)
        discrete, physical = self._models(belief, goals, assigned, telemetry, commands, now, h)
        incumbent_score = discrete.evaluate(incumbent.references, incumbent.holds)
        incumbent_risk = physical.evaluate_references(incumbent.references, incumbent.holds)
        top = None
        if not planner_fallback:
            priority = self._priority(discrete, incumbent_score, incumbent_risk.at(h),
                                      recovery=not self._feasible(incumbent_score, incumbent_risk, h))
            seen = {(incumbent.references, incumbent.holds), (nominal.references, nominal.holds)}
            for candidate in self._edits(paths, incumbent, nominal, priority):
                key = candidate.references, candidate.holds
                if key in seen:
                    continue
                if len(seen) >= self.config.max_candidates + 2:
                    break
                seen.add(key)
                score = discrete.evaluate(*key)
                rank = (_mean(score.service_value), _mean(score.completed), -_mean(score.residual))
                if top is None or rank > top[0]:
                    top = rank, candidate, score
        rows = {}
        options = [(incumbent, incumbent_score, incumbent_risk),
                   (nominal, discrete.evaluate(nominal.references, nominal.holds),
                    physical.evaluate_references(nominal.references, nominal.holds))]
        if top is not None:
            _, candidate, score = top
            options.append((candidate, score, physical.evaluate_references(candidate.references, candidate.holds)))
        for i, (command, score, motion) in enumerate(options):
            difference = score.service_value - incumbent_score.service_value
            rows[("forward", "nominal", "single_edit")[i]] = {
                "label": command.label, "indices": command.indices, "holds": command.holds,
                "references": command.references,
                "service_value": _mean(score.service_value), "completed": _mean(score.completed),
                "expected_interventions": _mean(score.interventions),
                "paired_service_gain": _mean(difference),
                "paired_gain_fraction": _mean(difference > 0),
                "paired_loss_fraction": _mean(difference < 0),
                "prefilter_probability": score.discrete_risks[h],
                "unsafe_probability": motion.at(h).unsafe_probability,
                "feasible": self._feasible(score, motion, h),
            }
        return {"horizon": h, "options": rows}
