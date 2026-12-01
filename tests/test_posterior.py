import numpy as np
import pytest

from bpc_rhcr import ComponentFactor, JointBelief, capturing_estimator_class


def test_joint_sampling_preserves_correlations_inside_component():
    factor = ComponentFactor.from_mapping(
        (0, 1),
        {
            ((0, 0), (1, 0)): 0.5,
            ((1, 0), (0, 0)): 0.5,
        },
    )
    belief = JointBelief(agent_count=2, factors=(factor,))
    samples = belief.sample(500, np.random.default_rng(4))
    assert set(samples) == {
        ((0, 0), (1, 0)),
        ((1, 0), (0, 0)),
    }
    marginals = belief.marginals()
    assert marginals[0] == {(0, 0): 0.5, (1, 0): 0.5}
    assert marginals[1] == {(0, 0): 0.5, (1, 0): 0.5}


def test_disconnected_component_factors_are_sampled_as_factors():
    belief = JointBelief(
        agent_count=2,
        factors=(
            ComponentFactor.from_mapping((0,), {((0, 0),): 0.5, ((0, 1),): 0.5}),
            ComponentFactor.from_mapping((1,), {((3, 0),): 0.5, ((3, 1),): 0.5}),
        ),
    )
    samples = set(belief.sample(2000, np.random.default_rng(7)))
    assert samples == {
        ((0, 0), (3, 0)),
        ((0, 0), (3, 1)),
        ((0, 1), (3, 0)),
        ((0, 1), (3, 1)),
    }


class _DummyComponentEstimator:
    def estimate(self, messages, paths, actions, current_step, history_conditioning=False):
        if history_conditioning:
            raise RuntimeError("synthetic zero-likelihood history")
        return self._exact((0, 1), (), ())

    def _exact(self, ids, initial, commands):
        return {
            ((0, 0), (1, 0)): 0.7,
            ((1, 0), (0, 0)): 0.3,
        }

    def _sample(self, ids, initial, commands, anchor):
        raise AssertionError("exact path should be used")


def test_capture_mixin_intercepts_joint_component_before_marginalization():
    CapturingEstimator = capturing_estimator_class(_DummyComponentEstimator)
    estimator = CapturingEstimator()
    messages = [object(), object()]
    estimator.estimate(messages, {}, [], 0)
    belief = estimator.get_joint_belief()
    assert belief.agent_count == 2
    assert belief.factors[0].agent_ids == (0, 1)
    assert belief.factors[0].support_size == 2
    assert belief.factors[0].states[0][1] == pytest.approx(0.3) or belief.factors[0].states[0][1] == pytest.approx(0.7)


def test_failed_history_conditioning_retains_last_valid_prior():
    CapturingEstimator = capturing_estimator_class(_DummyComponentEstimator)
    estimator = CapturingEstimator()
    messages = [object(), object()]
    estimator.estimate(messages, {}, [], 0)
    prior = estimator.get_joint_belief()
    with pytest.raises(RuntimeError, match="zero-likelihood"):
        estimator.estimate(messages, {}, [], 0, history_conditioning=True)
    assert estimator.get_joint_belief() is prior


def test_failed_conditioning_clears_stale_capture_from_previous_cycle():
    class Estimator(_DummyComponentEstimator):
        def estimate(self, messages, paths, actions, current_step, history_conditioning=False):
            if history_conditioning and current_step != 0:
                raise RuntimeError("zero-likelihood")
            return self._exact((0, 1), (), ())

    estimator = capturing_estimator_class(Estimator)()
    messages = [object(), object()]
    estimator.estimate(messages, {}, [], 0, history_conditioning=True)
    old = estimator.get_joint_belief(conditioned=True)
    estimator.estimate(messages, {}, [], 2)
    fresh = estimator.get_joint_belief(conditioned=False)
    assert fresh is not old
    with pytest.raises(RuntimeError, match="zero-likelihood"):
        estimator.estimate(messages, {}, [], 2, history_conditioning=True)
    assert estimator.get_joint_belief() is fresh
    with pytest.raises(RuntimeError, match="no successful"):
        estimator.get_joint_belief(conditioned=True)
    with pytest.raises(RuntimeError, match="zero-likelihood"):
        estimator.estimate(messages, {}, [], 4, history_conditioning=True)
    with pytest.raises(RuntimeError, match="no successful"):
        estimator.get_joint_belief()
