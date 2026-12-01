"""Optional adapter for the original RCSR Component + Task-History estimator."""
from __future__ import annotations

from contextlib import contextmanager

from ..joint_posterior import JointPosteriorCaptureMixin, capturing_estimator_class, patch_task_history_estimator


@contextmanager
def capture_task_history_posterior():
    """Context manager patching only the imported estimator class in this process.

    Example:
        with capture_task_history_posterior() as Capture:
            summary, tasks, planning = run_episode(spec, tape_path)
            belief = Capture.last_instance.get_joint_belief()
    """
    with patch_task_history_estimator() as captured:
        yield captured


__all__ = [
    "JointPosteriorCaptureMixin",
    "capturing_estimator_class",
    "capture_task_history_posterior",
]
