"""Causal local alternatives scored over the full fleet and short prefix."""
from collections import Counter
from dataclasses import dataclass

from .motion import TRACKING_MOVES, legal_transition, validate_joint_paths
from .short_horizon import FirstStepRisk


@dataclass(frozen=True)
class ShortRepairResult:
    paths: tuple
    before: float
    after: float
    accepted: tuple
    reasons: dict
    attempted_components: int


def repair_first_prefix(predictor, belief, paths, starts, goals, planner, model=None,
                        *, budget=.05, forbid_following=False, max_components=3):
    """Compare a normal RHCR retry and bounded temporal alternatives."""
    model = model or FirstStepRisk(predictor, belief, goals, seed=predictor.seed,
                                   samples=predictor.samples)
    paths = tuple(tuple(path) for path in paths)
    buildings = predictor.buildings
    horizon = len(paths[0]) - 1
    reasons = Counter()
    accepted = []
    attempts = 0

    def evaluate(candidate):
        refs = tuple(path[1] for path in candidate)
        holds = tuple(path[0] == path[1] for path in candidate)
        return model.evaluate(refs, holds)

    risk, progress, pairs, causes = evaluate(paths)
    before = risk
    for _ in range(max_components):
        if risk <= budget or not causes:
            break
        # Consider the strongest near-term pairs while leaving unrelated paths fixed.
        pair = max(pairs, key=lambda pair: (pairs[pair], tuple(-i for i in pair)))
        ids = frozenset(pair)
        attempts += 1
        candidates = set()
        proposal = planner.plan_component(agent_ids=ids, starts=starts, goals=goals,
                                          current_paths=paths, buildings=buildings, horizon=horizon)
        if proposal.success and set(proposal.paths) <= ids:
            candidates.add(tuple(tuple(proposal.paths.get(i, path)) for i, path in enumerate(paths)))
        else:
            reasons[proposal.reason or "planner_failed"] += 1

        # Insert waits without retiming any fixed UAV. Keep the original suffix
        # where possible, and include a hold for both members of the pair.
        for changed in ((pair[0],), (pair[1],), pair):
            for delay in range(1, min(horizon, 2) + 1):
                candidates.add(tuple(
                    (path[0],) * delay + path[:len(path) - delay] if i in changed else path
                    for i, path in enumerate(paths)
                ))

        if horizon >= 2:
            for i in pair:
                start, _, reconnect = paths[i][:3]
                for dx, dy in TRACKING_MOVES:
                    waypoint = start[0] + dx, start[1] + dy
                    if legal_transition(buildings, start, waypoint) and legal_transition(buildings, waypoint, reconnect):
                        candidate = list(paths)
                        candidate[i] = (start, waypoint, *paths[i][2:])
                        candidates.add(tuple(candidate))

        best = None
        for candidate in sorted(candidates):
            if candidate == paths:
                reasons["identical_paths"] += 1
                continue
            if not validate_joint_paths(buildings, candidate, starts, forbid_following=forbid_following):
                reasons["fleet_window_invalid"] += 1
                continue
            candidate_risk, candidate_progress, _, _ = evaluate(candidate)
            # Limit the immediate progress cost of a repair to approximately
            # one attempted move. Dispatch can still hold in an emergency.
            if candidate_progress < progress - 1.1:
                reasons["first_step_progress_loss"] += 1
                continue
            if candidate_risk >= risk - 1e-6:
                reasons["no_first_step_improvement"] += 1
                continue
            score = (candidate_risk > budget,
                     -candidate_progress if candidate_risk <= budget else candidate_risk,
                     candidate_risk, -candidate_progress)
            if best is None or score < best[0]:
                best = score, candidate
        if best is None:
            reasons["no_acceptable_candidate"] += 1
            break
        updated = best[1]
        accepted.append(tuple(i for i, (old, new) in enumerate(zip(paths, updated)) if old != new))
        paths = updated
        risk, progress, pairs, causes = evaluate(paths)
    return ShortRepairResult(paths, before, risk, tuple(accepted), dict(reasons), attempts)
