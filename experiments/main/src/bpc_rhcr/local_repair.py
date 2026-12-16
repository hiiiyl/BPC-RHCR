"""Compatibility import; implementation lives in risk_aware_local_repair.py."""
from .risk_aware_local_repair import (
    ComponentPlanResult,
    ComponentPlanner,
    RepairResult,
    RiskAwareLocalRepair,
)

__all__ = [
    "ComponentPlanResult",
    "ComponentPlanner",
    "RepairResult",
    "RiskAwareLocalRepair",
]
