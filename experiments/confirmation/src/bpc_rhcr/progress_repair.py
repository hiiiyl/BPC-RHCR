"""Bounded prefix repair using joint safety and multi-step task progress.

The evaluator is deliberately supplied by the caller: discrete and continuous
predictors must score *the same commands* on common random draws.  Paths retain
the nominal RHCR window; explicit hold commands are a separate, evaluated part
of every candidate.  A feasible result is a model-based decision, not a safety
certificate for unmodelled dynamics.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import chain, zip_longest
from math import hypot, isfinite
from typing import Callable, Mapping, Sequence

from .motion import TRACKING_MOVES, legal_transition, validate_joint_paths
from .types import Point

Paths = tuple[tuple[Point, ...], ...]
Holds = tuple[tuple[bool, ...], ...]


@dataclass(frozen=True)
class PrefixScore:
    horizon: int
    discrete_risk: float
    continuous_risk: float
    progress: float
    expected_waits: float = 0.0
    smoothness: float = 0.0
    near_risk: float = 0.0
    per_agent_progress: tuple[float, ...] = ()
    agent_risk: tuple[float, ...] = ()
    continuous_agent_risk: tuple[float, ...] = ()
    pair_risks: Mapping[tuple[int, int], float] = field(default_factory=dict)


@dataclass(frozen=True)
class ProgressRepairConfig:
    horizons: tuple[int, ...] = (1, 2, 4)
    discrete_budget: float = 0.05
    continuous_budget: float = 0.05
    max_evaluations: int = 17
    max_rounds: int = 2
    max_agents: int = 4
    max_progress_loss: float = 1.0
    max_near_increase: float = 0.02
    wait_weight: float = 0.03
    smoothness_weight: float = 0.002
    near_weight: float = 0.15
    fairness_weight: float = 0.10
    horizon_bonus: float = 0.01
    min_improvement: float = 1e-8

    def __post_init__(self):
        if not self.horizons or self.horizons[0] != 1 or tuple(sorted(set(self.horizons))) != self.horizons:
            raise ValueError("horizons must be unique increasing integers starting with 1")
        if any(int(h) != h or h < 1 for h in self.horizons):
            raise ValueError("horizons must be positive integers")
        if not all(isfinite(x) and 0 <= x <= 1 for x in (self.discrete_budget, self.continuous_budget)):
            raise ValueError("risk budgets must lie in [0, 1]")
        if self.max_evaluations < 1 or self.max_rounds < 0 or self.max_agents < 1:
            raise ValueError("invalid search limits")
        if any(int(x) != x for x in (self.max_evaluations, self.max_rounds, self.max_agents)):
            raise ValueError("search limits must be integers")
        if not all(isfinite(x) and x >= 0 for x in (
            self.max_progress_loss, self.max_near_increase, self.wait_weight,
            self.smoothness_weight, self.near_weight, self.fairness_weight,
            self.horizon_bonus, self.min_improvement,
        )):
            raise ValueError("score weights and allowances must be finite and nonnegative")


@dataclass(frozen=True)
class ProgressRepairResult:
    paths: Paths
    holds: Holds
    selected_horizon: int
    feasible: bool
    before_scores: Mapping[int, PrefixScore]
    after_scores: Mapping[int, PrefixScore]
    accepted: tuple[tuple[int, ...], ...]
    reasons: Mapping[str, int]
    evaluations: int

    @property
    def issued_holds(self) -> Holds:
        return self.holds[:self.selected_horizon]


def _paths(paths) -> Paths:
    return tuple(tuple(tuple(point) for point in path) for path in paths)


def _holds(paths: Paths, horizon: int, explicit=None) -> Holds:
    if explicit is None:
        return tuple(tuple(path[t] == path[t - 1] for path in paths) for t in range(1, horizon + 1))
    if len(explicit) != horizon or any(len(row) != len(paths) for row in explicit):
        raise ValueError("holds must have shape (maximum evaluation horizon, fleet size)")
    return tuple(tuple(bool(value) for value in row) for row in explicit)


def _validate_scores(scores, horizons, fleet):
    for h in horizons:
        if h not in scores or not isinstance(scores[h], PrefixScore) or scores[h].horizon != h:
            raise ValueError("evaluator must return a PrefixScore for every requested horizon")
        score = scores[h]
        if not all(isfinite(x) and 0 <= x <= 1 for x in (score.discrete_risk, score.continuous_risk, score.near_risk)):
            raise ValueError("evaluator returned an invalid risk probability")
        if not all(isfinite(x) for x in (score.progress, score.expected_waits, score.smoothness)):
            raise ValueError("evaluator returned a nonfinite score")
        if score.expected_waits < 0 or score.smoothness < 0:
            raise ValueError("wait and smoothness costs must be nonnegative")
        if score.per_agent_progress and (
            len(score.per_agent_progress) != fleet or not all(isfinite(x) for x in score.per_agent_progress)
        ):
            raise ValueError("per_agent_progress must contain one finite value per UAV")
        for field_name in ("agent_risk", "continuous_agent_risk"):
            risks = getattr(score, field_name)
            if risks and (len(risks) != fleet or not all(isfinite(x) and 0 <= x <= 1 for x in risks)):
                raise ValueError(f"{field_name} must contain one probability per UAV")
        if any(
            len(pair) != 2 or not 0 <= pair[0] < pair[1] < fleet or not isfinite(risk) or not 0 <= risk <= 1
            for pair, risk in score.pair_risks.items()
        ):
            raise ValueError("invalid pair risk")
    # Event probabilities are unions over complete prefixes. Reject incompatible
    # evaluator output instead of silently choosing a spurious long commitment.
    for left, right in zip(horizons, horizons[1:]):
        if any(getattr(scores[right], name) + 1e-12 < getattr(scores[left], name)
               for name in ("discrete_risk", "continuous_risk", "near_risk")):
            raise ValueError("prefix event probabilities must be nondecreasing")


def _utility(score: PrefixScore, config: ProgressRepairConfig, fleet: int, wait_ages) -> float:
    fairness = 0.0
    if score.per_agent_progress:
        # A bounded debt prevents indefinite preference for a recently moving UAV
        # without allowing one old task to swamp fleet progress or safety.
        fairness = sum(min(age, 10.0) / 10.0 * progress
                       for age, progress in zip(wait_ages, score.per_agent_progress))
    h = score.horizon
    return (
        (score.progress + config.fairness_weight * fairness) / h
        - config.wait_weight * score.expected_waits / (fleet * h)
        - config.smoothness_weight * score.smoothness / h
        - config.near_weight * score.near_risk
        + config.horizon_bonus * (h - 1) / h
    )


def _decision(scores, config, fleet, wait_ages):
    feasible = [scores[h] for h in scores if
                scores[h].discrete_risk <= config.discrete_budget + 1e-12 and
                scores[h].continuous_risk <= config.continuous_budget + 1e-12]
    if feasible:
        selected = (min(feasible, key=lambda s: s.horizon)
                    if max(s.progress for s in feasible) <= config.min_improvement
                    else max(feasible, key=lambda s: (_utility(s, config, fleet, wait_ages), s.horizon)))
        return selected.horizon, True, (0.0, -_utility(selected, config, fleet, wait_ages), -selected.horizon)
    # Replan after one step if no evaluated prefix meets both model budgets.
    # Continuous collision risk has priority over the pre-filter grid event.
    selected = scores[1]
    return 1, False, (1.0, selected.continuous_risk, selected.discrete_risk,
                      selected.near_risk, -_utility(selected, config, fleet, wait_ages))


def _admissible(scores, anchor, horizons, config, *, guard_tail=True):
    last = horizons[-1]
    if scores[last].progress < anchor[last].progress - config.max_progress_loss - 1e-12:
        return "multistep_progress_loss"
    if not guard_tail:
        # After safety recovery the selected-prefix budget check remains the
        # safety gate. A later unissued suffix will be reconsidered next cycle.
        return ""
    for h in horizons:
        for field_name, budget in (("discrete_risk", config.discrete_budget),
                                   ("continuous_risk", config.continuous_budget)):
            if getattr(scores[h], field_name) > max(getattr(anchor[h], field_name), budget) + 1e-12:
                return "later_prefix_risk_increase"
        if scores[h].near_risk > anchor[h].near_risk + config.max_near_increase + 1e-12:
            return "near_risk_increase"
    return ""


def _targets(scores, horizon, fleet, wait_ages, config):
    score = scores[horizon]
    priorities = list(score.agent_risk) if score.agent_risk else [0.0] * fleet
    for pair, risk in score.pair_risks.items():
        for i in pair:
            priorities[i] = max(priorities[i], risk)
    ordered = sorted(range(fleet), key=lambda i: (-priorities[i], -min(wait_ages[i], 10), i))
    immediate = scores[1].continuous_agent_risk
    physical = (sorted((i for i in range(fleet) if immediate[i] > 0),
                       key=lambda i: (-immediate[i], i))[:min(2, config.max_agents)]
                if immediate else [])
    # Do not let a large, filter-resolvable grid conflict displace an impending
    # physical contact/obstacle hazard from a bounded candidate search.
    ids = (physical + [i for i in ordered if i not in physical])[:config.max_agents]
    pairs = sorted(score.pair_risks, key=lambda p: (-score.pair_risks[p], p))
    # Include only local pairs whose members are within this bounded repair set.
    pairs = [pair for pair in pairs if all(i in ids for i in pair) and score.pair_risks[pair] > 0]
    return tuple(ids), tuple(pairs[:2])


def _nominal_order(paths, holds, goals, horizon):
    progress = sum(hypot(path[0][0] - goal[0], path[0][1] - goal[1]) -
                   hypot(path[horizon][0] - goal[0], path[horizon][1] - goal[1])
                   for path, goal in zip(paths, goals))
    turns = sum(
        (path[t + 1][0] - 2 * path[t][0] + path[t - 1][0]) ** 2 +
        (path[t + 1][1] - 2 * path[t][1] + path[t - 1][1]) ** 2
        for path in paths for t in range(1, horizon)
    )
    return -progress, turns, sum(sum(row) for row in holds), paths, holds


def _candidates(paths, holds, starts, goals, buildings, ids, pairs, horizon, planner):
    """Interleave geometric, temporal and command-only alternatives fairly.

    The cheap ordering only limits the search budget. Acceptance always uses the
    caller's full joint rollout, including later steps and physical inertia.
    """
    groups = {kind: set() for kind in ("replan", "detour", "retime", "hold", "release")}

    def path_commands(candidate):
        changed = {i for i, (old, new) in enumerate(zip(paths, candidate)) if old != new}
        nominal = _holds(candidate, horizon)
        return tuple(tuple(nominal[t][i] if i in changed else value
                           for i, value in enumerate(row)) for t, row in enumerate(holds))

    if planner is not None and ids:
        proposal = planner.plan_component(agent_ids=frozenset(ids), starts=starts, goals=goals,
                                          current_paths=paths, buildings=buildings,
                                          horizon=len(paths[0]) - 1)
        if proposal.success:
            if not set(proposal.paths) <= set(ids):
                raise ValueError("component planner changed a UAV outside its repair set")
            candidate = tuple(tuple(proposal.paths.get(i, path)) for i, path in enumerate(paths))
            groups["replan"].add((candidate, path_commands(candidate)))

    for i in ids:
        path = paths[i]
        # Replace an early waypoint while keeping both reconnection transitions.
        for t in range(1, min(3, len(path) - 1)):
            start, reconnect = path[t - 1], path[t + 1]
            for dx, dy in TRACKING_MOVES:
                waypoint = start[0] + dx, start[1] + dy
                if waypoint != path[t] and legal_transition(buildings, start, waypoint) and legal_transition(buildings, waypoint, reconnect):
                    candidate = list(paths)
                    candidate[i] = (*path[:t], waypoint, *path[t + 1:])
                    candidate = tuple(candidate)
                    groups["detour"].add((candidate, path_commands(candidate)))
        # Insert a wait at t=0 or t=1, preserving the global planning-window size.
        for t in range(min(2, len(path) - 1)):
            for delay in (1, 2):
                if t + delay >= len(path):
                    continue
                candidate = list(paths)
                candidate[i] = (*path[:t + 1], *((path[t],) * delay), *path[t + 1:len(path) - delay])
                candidate = tuple(candidate)
                groups["retime"].add((candidate, path_commands(candidate)))
        # Removing an existing early wait can recover progress without inventing
        # a graph jump; the final waypoint is padded to maintain window length.
        for t in range(1, min(horizon + 1, len(path))):
            if path[t] == path[t - 1]:
                candidate = list(paths)
                candidate[i] = (*path[:t], *path[t + 1:], path[-1])
                candidate = tuple(candidate)
                groups["release"].add((candidate, path_commands(candidate)))
        for count in (1, min(2, horizon)):
            candidate_holds = tuple(tuple(True if a == i and t < count else value
                                           for a, value in enumerate(row))
                                    for t, row in enumerate(holds))
            groups["hold"].add((paths, candidate_holds))
        if any(holds[t][i] for t in range(min(2, horizon))):
            candidate_holds = tuple(tuple(False if a == i and t < 2 else value
                                           for a, value in enumerate(row))
                                    for t, row in enumerate(holds))
            groups["release"].add((paths, candidate_holds))
    for pair in pairs:
        candidate_holds = tuple(tuple(True if a in pair and t == 0 else value
                                       for a, value in enumerate(row))
                                for t, row in enumerate(holds))
        groups["hold"].add((paths, candidate_holds))

    focus_order = {agent: rank for rank, agent in enumerate(ids)}

    def focused_order(candidate):
        candidate_paths, candidate_holds = candidate
        changed = [i for i, (old, new) in enumerate(zip(paths, candidate_paths))
                   if old != new or any(a[i] != b[i] for a, b in zip(holds, candidate_holds))]
        rank = min((focus_order.get(i, len(ids)) for i in changed), default=len(ids))
        return rank, _nominal_order(*candidate, goals, horizon)

    ordered = [sorted(group, key=focused_order) for group in groups.values()]
    for row in zip_longest(*ordered):
        for candidate in row:
            if candidate is not None:
                yield candidate


def repair_progress_prefix(
    paths, starts, goals, buildings,
    evaluate: Callable[[Paths, Holds], Mapping[int, PrefixScore]],
    *, config: ProgressRepairConfig | None = None, planner=None,
    wait_ages: Sequence[float] | None = None, forbid_following: bool = False,
    initial_holds=None, seed_candidates=(),
) -> ProgressRepairResult:
    """Repair paths and commands with bounded, common-random-number evaluation.

    ``evaluate`` must be deterministic within this call, score all configured
    prefixes that fit the planning window, and use the supplied explicit holds.
    ``seed_candidates`` is an optional sequence of ``(paths, holds)`` pairs; e.g.
    the previously frozen A5 result can compete without becoming a hidden default.
    Every accepted candidate satisfies the full-window graph validator. Ordinary
    optimization retains the original plan's multi-step progress/risk guards.
    A jointly feasible issued prefix takes priority over an infeasible current
    decision even when recovery costs progress or its unissued suffix has risk;
    this override is explicit in diagnostics. Holds may differ from path waits
    because the execution model, not nominal geometry, evaluates commands.
    """
    config = config or ProgressRepairConfig()
    current = _paths(paths)
    if not current or not validate_joint_paths(buildings, current, starts, forbid_following=forbid_following):
        raise ValueError("initial paths must be a valid full-fleet RHCR window")
    if len(goals) != len(current) or len(current[0]) < 2:
        raise ValueError("one goal per UAV and an executable transition are required")
    horizons = tuple(h for h in config.horizons if h < len(current[0]))
    last = horizons[-1]
    current_holds = _holds(current, last, initial_holds)
    ages = tuple(float(x) for x in (wait_ages if wait_ages is not None else (0,) * len(current)))
    if len(ages) != len(current) or any(not isfinite(x) or x < 0 for x in ages):
        raise ValueError("wait_ages must contain one finite nonnegative value per UAV")
    reasons = Counter()
    accepted = []
    cache = {}

    def score(candidate, commands):
        key = candidate, commands
        if key not in cache:
            values = dict(evaluate(candidate, commands))
            _validate_scores(values, horizons, len(current))
            cache[key] = {h: values[h] for h in horizons}
        return cache[key]

    anchor = score(current, current_holds)
    current_scores = anchor
    selected, feasible, current_key = _decision(current_scores, config, len(current), ages)
    initial_feasible = feasible
    seeds = [(_paths(p), _holds(_paths(p), last, c)) for p, c in seed_candidates]

    for round_index in range(config.max_rounds):
        if len(cache) >= config.max_evaluations:
            break
        ids, pairs = _targets(current_scores, last, len(current), ages, config)
        candidates = _candidates(current, current_holds, starts, goals, buildings,
                                 ids, pairs, last, planner)
        best = None
        remaining_rounds = config.max_rounds - round_index
        round_limit = len(cache) + max(1, (config.max_evaluations - len(cache)) // remaining_rounds)
        # A seed is a candidate, and receives exactly the same validation and
        # evaluation as generated alternatives. It never bypasses the guards.
        for candidate, commands in chain(seeds if round_index == 0 else (), candidates):
            if len(cache) >= round_limit:
                break
            if (candidate, commands) in cache:
                reasons["duplicate_candidate"] += 1
                continue
            if any(len(path) != len(current[0]) for path in candidate) or not validate_joint_paths(
                    buildings, candidate, starts, forbid_following=forbid_following):
                reasons["fleet_window_invalid"] += 1
                continue
            values = score(candidate, commands)
            chosen, is_feasible, key = _decision(values, config, len(current), ages)
            safety_recovery = not feasible and is_feasible
            recovering_progress = not initial_feasible and feasible and is_feasible
            guard_anchor = current_scores if recovering_progress else anchor
            original_rejection = _admissible(values, guard_anchor, horizons, config)
            rejection = ("" if safety_recovery else
                         _admissible(values, guard_anchor, horizons, config,
                                     guard_tail=not recovering_progress))
            if rejection:
                reasons[rejection] += 1
                continue
            improves = key < current_key
            if improves and is_feasible and feasible:
                improves = key[1] <= current_key[1] - config.min_improvement
            if not improves:
                reasons["no_joint_objective_improvement"] += 1
                continue
            if best is None or key < best[0]:
                override = ("safety_recovery_progress_override" if original_rejection == "multistep_progress_loss"
                            else "safety_recovery_unissued_risk_override" if original_rejection else "")
                best = key, candidate, commands, values, chosen, is_feasible, override
        if best is None:
            reasons["no_acceptable_candidate"] += 1
            break
        key, updated, commands, values, selected, feasible, override = best
        if override:
            reasons[override] += 1
        changed = tuple(i for i, (left, right) in enumerate(zip(current, updated))
                        if left != right or any(a[i] != b[i] for a, b in zip(current_holds, commands)))
        accepted.append(changed)
        current, current_holds, current_scores, current_key = updated, commands, values, key

    return ProgressRepairResult(current, current_holds, selected, feasible, anchor,
                                current_scores, tuple(accepted), dict(reasons), len(cache))
