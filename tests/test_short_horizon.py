from itertools import product

import numpy as np
import pytest

from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor
from bpc_rhcr.motion import detect_conflict_events, reference_projection
from bpc_rhcr.short_horizon import FirstStepRisk, choose_first_holds
from bpc_rhcr.short_repair import repair_first_prefix
from bpc_rhcr.risk_aware_local_repair import ComponentPlanResult


def test_first_step_matches_exhaustive_independent_deviations_on_joint_states():
    grid = np.zeros((6, 6), dtype=bool)
    grid[3, 3] = True
    states = {((0, 0), (1, 0), (2, 0), (4, 2)): .4,
              ((0, 1), (1, 1), (2, 0), (4, 2)): .6}
    belief = JointBelief(4, (ComponentFactor.from_mapping(range(4), states),))
    refs = ((1, 1), (0, 1), (1, 1), (3, 2))
    predictor = JointBeliefPredictor(grid, deviation_probability=.25)
    model = FirstStepRisk(predictor, belief, refs, seed=5, samples=64)
    for holds in ((False,) * 4, (False, False, True, False), (True,) * 4):
        expected = 0.
        for state, weight in states.items():
            for moves in product((False, True), repeat=4):
                proposal = tuple(reference_projection(grid, p, ref) if move and not hold else p
                                 for p, ref, move, hold in zip(state, refs, moves, holds))
                if detect_conflict_events(state, proposal, 1):
                    expected += weight * .75 ** sum(moves) * .25 ** (4 - sum(moves))
        assert model.evaluate(refs, holds)[0] == pytest.approx(expected)


def test_budget_dispatch_holds_inbound_uav_and_preserves_unrelated_movement():
    grid = np.zeros((6, 6), dtype=bool)
    starts = ((0, 0), (1, 0), (4, 4))
    refs = ((1, 0), (2, 0), (4, 5))
    belief = JointBelief(3, (ComponentFactor.from_mapping(range(3), {starts: 1.}),))
    predictor = JointBeliefPredictor(grid, deviation_probability=.25)
    model = FirstStepRisk(predictor, belief, refs, seed=5, samples=64)
    assert model.evaluate(refs, (False,) * 3)[0] == pytest.approx(.75)
    holds, risk, progress = choose_first_holds(model, refs, (False,) * 3, .05)
    assert holds == (True, False, False)
    assert risk == 0
    assert progress == pytest.approx(1.5)


def test_repair_explores_variants_when_rhcr_returns_identical_paths():
    grid = np.zeros((8, 8), dtype=bool)
    starts = ((1, 1), (3, 1), (6, 6))
    paths = (((1, 1), (0, 2), (1, 3)), ((3, 1), (3, 2), (3, 3)), ((6, 6), (6, 5), (6, 4)))
    goals = tuple(path[-1] for path in paths)
    belief = JointBelief(3, (ComponentFactor.from_mapping(range(3), {((1, 1), (0, 2), (6, 6)): 1.}),))

    class SamePlanner:
        def plan_component(self, *, agent_ids, current_paths, **kwargs):
            return ComponentPlanResult(True, {i: current_paths[i] for i in agent_ids})

    result = repair_first_prefix(JointBeliefPredictor(grid, deviation_probability=0),
                                 belief, paths, starts, goals, SamePlanner())
    assert result.reasons["identical_paths"]
    assert result.attempted_components == 1
    assert len(result.accepted) == 1
    assert result.paths[-1] == paths[-1]
    assert result.before == 1 and result.after == 0


def test_compiled_rollout_is_equal_to_original_with_obstacles_and_different_holds():
    pytest.importorskip("numba")
    from bpc_rhcr.fast_rollout import CompiledJointBeliefPredictor

    grid = np.zeros((7, 7), dtype=bool)
    grid[1, 4] = True
    support = {((0, 0), (1, 0), (3, 0), (5, 0)): .7,
               ((0, 2), (1, 1), (3, 2), (5, 0)): .3}
    belief = JointBelief(4, (ComponentFactor.from_mapping(range(4), support),))
    paths = (((0, 0), (1, 1), (0, 2), (1, 2)),
             ((1, 0), (0, 1), (1, 2), (0, 2)),
             ((3, 0), (2, 0), (1, 0), (1, 1)),
             ((5, 0), (4, 0), (3, 0), (3, 0)))
    for holds in (None, ((False,) * 4, (True, False, False, False), (False,) * 4)):
        slow = JointBeliefPredictor(grid, samples=91, seed=17)
        fast = CompiledJointBeliefPredictor(grid, samples=91, seed=17)
        assert fast.predict(belief, paths, explicit_holds=holds) == slow.predict(belief, paths, explicit_holds=holds)
