"""Compatibility import; implementation lives in risk_conflict_graph.py."""
from .risk_conflict_graph import RiskConflictGraph, RiskEdge, build_risk_conflict_graph

__all__ = ["RiskConflictGraph", "RiskEdge", "build_risk_conflict_graph"]
