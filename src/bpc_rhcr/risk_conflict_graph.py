"""Canonical public module for the risk-weighted conflict graph."""
from .conflict_graph import RiskConflictGraph, RiskEdge, build_risk_conflict_graph

__all__ = ["RiskConflictGraph", "RiskEdge", "build_risk_conflict_graph"]
