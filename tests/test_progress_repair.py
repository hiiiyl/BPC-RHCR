import numpy as np
import pytest

from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor
from bpc_rhcr.progress_repair import PrefixScore, ProgressRepairConfig, repair_progress_prefix, _candidates, _targets
from bpc_rhcr.progress_rollout import JointProgressEvaluator
from bpc_rhcr.risk_aware_local_repair import ComponentPlanResult


GRID = np.zeros((10, 10), dtype=bool)
PATHS = (((1, 1), (2, 1), (3, 1), (4, 1), (5, 1)),
         ((1, 6), (2, 6), (3, 6), (4, 6), (5, 6)))
STARTS = tuple(path[0] for path in PATHS)
GOALS = tuple(path[-1] for path in PATHS)
HOLDS = ((False, False),) * 4


def scores(discrete=(0, 0, 0), continuous=(0, 0, 0), progress=(1, 2, 4), **kwargs):
    return {h: PrefixScore(h, d, c, p, **kwargs)
            for h, d, c, p in zip((1, 2, 4), discrete, continuous, progress)}


def run(evaluate, **kwargs):
    return repair_progress_prefix(PATHS, STARTS, GOALS, GRID, evaluate, **kwargs)


def test_safe_progress_rate_prefers_longer_commitment_but_guards_later_risk():
    config = ProgressRepairConfig(max_rounds=0)
    assert run(lambda p, h: scores(), config=config).selected_horizon == 4
    limited = run(lambda p, h: scores(continuous=(0, 0, .3)), config=config)
    assert limited.selected_horizon == 2
    assert limited.feasible
    stalled = run(lambda p, h: scores(progress=(0, 0, 0)), config=config)
    assert stalled.selected_horizon == 1


def test_infeasible_result_does_not_claim_budget_compliance():
    result = run(lambda p, h: scores(continuous=(.2, .3, .4)),
                 config=ProgressRepairConfig(max_rounds=0))
    assert not result.feasible
    assert result.selected_horizon == 1
    assert result.after_scores[1].continuous_risk == .2


def test_multistep_progress_guard_rejects_short_term_safe_stall():
    commands = ((True, False),) + HOLDS[1:]
    before = scores()
    after = scores(progress=(0, .2, .5))
    result = run(lambda p, h: after if h == commands else before,
                 config=ProgressRepairConfig(max_evaluations=2, max_rounds=1),
                 seed_candidates=((PATHS, commands),))
    assert result.paths == PATHS and result.holds == HOLDS
    assert not result.accepted
    assert result.reasons["multistep_progress_loss"] == 1


def test_improved_first_step_cannot_hide_a_worse_later_prefix():
    commands = ((True, False),) + HOLDS[1:]
    before = scores(discrete=(0, .03, .04))
    after = scores(discrete=(0, .02, .8))
    result = run(lambda p, h: after if h == commands else before,
                 config=ProgressRepairConfig(max_evaluations=2, max_rounds=1),
                 seed_candidates=((PATHS, commands),))
    assert result.holds == HOLDS
    assert result.reasons["later_prefix_risk_increase"] == 1


def test_feasible_issued_prefix_overrides_infeasible_plans_progress_and_unissued_risk():
    commands = ((True, False),) + HOLDS[1:]
    before = scores(discrete=(.2, .3, .4))
    # Only h=1 will be executed. Rejecting it because h=4 loses progress or
    # becomes risky would retain a known over-budget immediate dispatch.
    after = scores(discrete=(0, .6, .8), progress=(0, .2, .5))
    result = run(lambda p, h: after if h == commands else before,
                 config=ProgressRepairConfig(max_evaluations=2, max_rounds=1),
                 seed_candidates=((PATHS, commands),))
    assert result.holds == commands and result.feasible
    assert result.selected_horizon == 1
    assert result.after_scores[1].discrete_risk == 0
    assert result.reasons["safety_recovery_progress_override"] == 1


def test_immediate_physical_hazard_has_reserved_search_slots_and_candidate_priority():
    values = scores(agent_risk=(.99, .2), continuous_agent_risk=(0, .2))
    ids, pairs = _targets(values, 4, 2, (0, 0), ProgressRepairConfig(max_agents=1))
    assert ids == (1,)
    candidates = list(_candidates(PATHS, HOLDS, STARTS, GOALS, GRID, (1, 0), (), 4, None))
    first_path_change = next(paths for paths, holds in candidates if paths != PATHS)
    first_hold_change = next(holds for paths, holds in candidates if paths == PATHS and holds != HOLDS)
    assert first_path_change[0] == PATHS[0] and first_path_change[1] != PATHS[1]
    assert first_hold_change[0] == (False, True)


def test_explicit_hold_is_part_of_the_evaluated_candidate_and_preserves_outsider():
    commands = ((True, False),) + HOLDS[1:]
    called = []

    def evaluate(paths, holds):
        called.append((paths, holds))
        return scores(progress=(0, 1.5, 3.5)) if holds == commands else scores(discrete=(.2, .2, .2))

    result = run(evaluate, config=ProgressRepairConfig(max_evaluations=2, max_rounds=1),
                 seed_candidates=((PATHS, commands),))
    assert result.paths == PATHS
    assert result.holds == commands
    assert result.accepted == ((0,),)
    assert result.feasible
    assert called == [(PATHS, HOLDS), (PATHS, commands)]
    assert result.holds[0][1] is False


def test_seed_candidate_must_pass_full_fleet_window_validation():
    invalid = (PATHS[0], ((1, 6), (2, 5), (3, 4), (4, 3), (5, 1)))
    seen = []

    def evaluate(paths, holds):
        seen.append(paths)
        return scores()

    result = run(evaluate, config=ProgressRepairConfig(max_evaluations=2, max_rounds=1),
                 seed_candidates=((invalid, HOLDS),))
    assert invalid not in seen
    assert result.reasons["fleet_window_invalid"] >= 1


def test_local_planner_cannot_modify_an_agent_outside_the_repair_set():
    class BadPlanner:
        def plan_component(self, *, agent_ids, **kwargs):
            assert agent_ids == frozenset((0,))
            return ComponentPlanResult(True, {1: PATHS[1]})

    with pytest.raises(ValueError, match="outside its repair set"):
        run(lambda p, h: scores(agent_risk=(1, 0)), planner=BadPlanner(),
            config=ProgressRepairConfig(max_agents=1))


def test_local_path_candidates_preserve_an_outsiders_explicit_commands():
    # Agent 1's controller-commanded hold differs from its moving nominal path.
    # Repairing agent 0 must not silently release it during path hold derivation.
    explicit = ((False, True),) + HOLDS[1:]
    candidates = list(_candidates(PATHS, explicit, STARTS, GOALS, GRID, (0,), (), 4, None))
    assert any(paths[0] != PATHS[0] for paths, _ in candidates)
    for paths, holds in candidates:
        assert paths[1] == PATHS[1]
        assert tuple(row[1] for row in holds) == tuple(row[1] for row in explicit)


def test_fairness_prefers_progress_for_a_long_waiting_agent_at_equal_fleet_progress():
    commands = ((True, False),) + HOLDS[1:]
    before = {h: PrefixScore(h, 0, 0, h, per_agent_progress=(h, 0)) for h in (1, 2, 4)}
    after = {h: PrefixScore(h, 0, 0, h, per_agent_progress=(0, h)) for h in (1, 2, 4)}
    result = run(lambda p, h: after if h == commands else before, wait_ages=(0, 20),
                 config=ProgressRepairConfig(max_evaluations=2, max_rounds=1),
                 seed_candidates=((PATHS, commands),))
    assert result.holds == commands
    assert result.accepted == ((0,),)


def test_nonmonotone_or_missing_prefix_scores_are_rejected():
    with pytest.raises(ValueError, match="nondecreasing"):
        run(lambda p, h: scores(discrete=(.2, .1, .3)))
    with pytest.raises(ValueError, match="every requested horizon"):
        run(lambda p, h: {1: PrefixScore(1, 0, 0, 1)})


def test_actual_filtered_progress_does_not_credit_a_move_into_an_occupied_cell():
    state = ((1, 1), (2, 1))
    belief = JointBelief(2, (ComponentFactor.from_mapping((0, 1), {state: 1.0}),))
    predictor = JointBeliefPredictor(GRID, deviation_probability=0, samples=1)
    evaluator = JointProgressEvaluator(predictor, belief, ((3, 1), (4, 1)), samples=1)
    paths = (((1, 1), (2, 1), (3, 1)), ((2, 1), (3, 1), (4, 1)))
    result = evaluator.evaluate(paths, ((False, False),) * 2, 2)
    # The first UAV is blocked by the *start* occupancy of the second one,
    # although the nominal path family would appear to move both UAVs forward.
    assert result[1].per_agent_progress == (0, 1)
    assert result[1].progress == 1
    assert result[1].expected_waits == 1
    assert result[2].per_agent_progress == (1, 2)


def test_progress_samples_share_prefixes_and_keep_joint_correlation():
    support = {((1, 1), (1, 6)): .5, ((1, 2), (1, 7)): .5}
    belief = JointBelief(2, (ComponentFactor.from_mapping((0, 1), support),))
    predictor = JointBeliefPredictor(GRID, deviation_probability=.25)
    evaluator = JointProgressEvaluator(predictor, belief, GOALS, samples=31, seed=19)
    assert set(evaluator.initial_states) <= set(support)
    long = evaluator.evaluate(PATHS, HOLDS, 4)
    short = evaluator.evaluate(PATHS, HOLDS[:2], 2)
    assert short[1] == long[1]
    assert short[2] == long[2]
    assert evaluator.evaluate(PATHS, HOLDS, 4) == long
    assert evaluator.evaluate(PATHS, ((True, True),) * 4, 4)[4].progress == 0


def test_accelerated_progress_is_identical_to_audited_scalar_execution():
    grid = np.zeros((8, 8), dtype=bool)
    grid[3, 3] = True
    states = {((0, 0), (1, 0), (2, 0)): .4, ((0, 1), (1, 1), (2, 0)): .6}
    belief = JointBelief(3, (ComponentFactor.from_mapping(range(3), states),))
    paths = (((0, 0), (1, 1), (2, 1), (2, 2), (1, 2)),
             ((1, 0), (0, 1), (1, 1), (2, 1), (2, 2)),
             ((2, 0), (1, 0), (0, 1), (1, 2), (2, 2)))
    goals = ((6, 6), (0, 7), (7, 1))
    holds = ((False, False, True), (False, True, False), (False,) * 3, (False,) * 3)
    for probability in (0, .25, 1):
        predictor = JointBeliefPredictor(grid, deviation_probability=probability)
        fast = JointProgressEvaluator(predictor, belief, goals, samples=41, seed=29)
        scalar = JointProgressEvaluator(predictor, belief, goals, samples=41, seed=29, use_acceleration=False)
        assert fast.evaluate(paths, holds, 4) == scalar.evaluate(paths, holds, 4)


def test_evaluation_budget_is_hard_and_initial_plan_is_scored_only_once():
    calls = []

    def evaluate(paths, holds):
        calls.append((paths, holds))
        return scores()

    result = run(evaluate, config=ProgressRepairConfig(max_evaluations=5, max_rounds=2))
    assert result.evaluations == len(calls) <= 5
    assert len(set(calls)) == len(calls)
