"""Joint-posterior capture for the original RCSR component estimator."""
from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
from typing import Any, Mapping, Sequence

from .types import ComponentFactor, JointBelief


class JointPosteriorCaptureMixin:
    """Mixin placed before an RCSR Component estimator in the MRO.

    It captures the state mapping returned by each component's exact or particle
    inference routine before the base estimator marginalizes that mapping. The
    capture therefore retains correlations within each component.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_joint_belief: JointBelief | None = None
        self.last_unconditioned_joint_belief: JointBelief | None = None
        self.last_conditioned_joint_belief: JointBelief | None = None
        self._bpc_pending_factors: list[ComponentFactor] = []
        self._bpc_current_step: int | None = None

    def estimate(self, *args, **kwargs):
        messages = args[0] if args else kwargs.get("messages")
        if messages is None:
            raise TypeError("RCSR estimate must receive its delivered messages")
        current_step = args[3] if len(args) > 3 else kwargs.get("current_step")
        if current_step is None:
            raise TypeError("RCSR estimate must receive current_step")
        conditioned = bool(kwargs.get("history_conditioning", False))
        if current_step != self._bpc_current_step:
            self.last_joint_belief = None
            self.last_unconditioned_joint_belief = None
            self.last_conditioned_joint_belief = None
            self._bpc_current_step = current_step
        if conditioned:
            self.last_conditioned_joint_belief = None
        else:
            self.last_unconditioned_joint_belief = None
            self.last_conditioned_joint_belief = None
        self.last_joint_belief = self.last_unconditioned_joint_belief
        self._bpc_pending_factors = []
        try:
            result = super().estimate(*args, **kwargs)
            if not self._bpc_pending_factors:
                raise RuntimeError(
                    "the wrapped estimator returned no component joint posterior; "
                    "wrap the Component + Task-History estimator, not a marginal estimator"
                )
            belief = JointBelief(
                agent_count=len(messages),
                factors=tuple(self._bpc_pending_factors),
            )
        except BaseException:
            self._bpc_pending_factors = []
            raise

        self.last_joint_belief = belief
        if conditioned:
            self.last_conditioned_joint_belief = belief
        else:
            self.last_unconditioned_joint_belief = belief
        self._bpc_pending_factors = []
        return result

    def _exact(self, ids, initial, commands):
        states = super()._exact(ids, initial, commands)
        if states is not None:
            self._capture_component(ids, states)
        return states

    def _sample(self, ids, initial, commands, anchor):
        states = super()._sample(ids, initial, commands, anchor)
        self._capture_component(ids, states)
        return states

    def _capture_component(self, ids, states: Mapping):
        self._bpc_pending_factors.append(ComponentFactor.from_mapping(ids, states))

    def get_joint_belief(self, *, conditioned: bool | None = None) -> JointBelief:
        if conditioned is True:
            belief = self.last_conditioned_joint_belief
        elif conditioned is False:
            belief = self.last_unconditioned_joint_belief
        else:
            belief = self.last_joint_belief
        if belief is None:
            raise RuntimeError("no successful joint-posterior capture is available")
        return belief


def capturing_estimator_class(base_class):
    """Return a capture-enabled subclass without editing the RCSR source tree."""
    return type(
        f"BPC{base_class.__name__}",
        (JointPosteriorCaptureMixin, base_class),
        {"__module__": base_class.__module__},
    )


@contextmanager
def patch_task_history_estimator(module_name: str = "urban_lifelong_planning.task_history"):
    """Temporarily patch the estimator imported inside revision_experiment.run_episode.

    The patch is process-local. Use one worker process per episode, as the
    original RCSR experiment runner does. The yielded class exposes
    last_instance, whose last_joint_belief contains the most recent successful
    prior or history-conditioned posterior for the current planning step.
    """
    module = import_module(module_name)
    original = module.TaskHistoryComponentEstimator
    captured_class = capturing_estimator_class(original)
    captured_class.last_instance = None

    original_init = captured_class.__init__

    def init_and_register(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        captured_class.last_instance = self

    captured_class.__init__ = init_and_register
    module.TaskHistoryComponentEstimator = captured_class
    try:
        yield captured_class
    finally:
        module.TaskHistoryComponentEstimator = original


def joint_belief_from_component_records(
    agent_count: int, records: Sequence[tuple[Sequence[int], Mapping]]
) -> JointBelief:
    """Build a belief from explicit component IDs and joint-state mappings."""
    factors = tuple(
        ComponentFactor.from_mapping(agent_ids, state_masses)
        for agent_ids, state_masses in records
    )
    return JointBelief(agent_count=agent_count, factors=factors)
