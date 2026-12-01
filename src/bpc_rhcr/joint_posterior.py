"""Canonical public module for RCSR joint-posterior capture."""
from .posterior import (
    JointPosteriorCaptureMixin,
    capturing_estimator_class,
    joint_belief_from_component_records,
    patch_task_history_estimator,
)
from .types import ComponentFactor, JointBelief

__all__ = [
    "ComponentFactor",
    "JointBelief",
    "JointPosteriorCaptureMixin",
    "capturing_estimator_class",
    "joint_belief_from_component_records",
    "patch_task_history_estimator",
]
