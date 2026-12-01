"""Compatibility import; implementation lives in joint_posterior.py."""
from .joint_posterior import (
    JointPosteriorCaptureMixin,
    capturing_estimator_class,
    joint_belief_from_component_records,
    patch_task_history_estimator,
)

__all__ = [
    "JointPosteriorCaptureMixin",
    "capturing_estimator_class",
    "joint_belief_from_component_records",
    "patch_task_history_estimator",
]
