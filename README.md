# BPC-RHCR

Belief-Predictive Conflict-aware Rolling-Horizon Coordination for multi-UAV systems under delayed feedback.

This repository is the independent successor implementation to RCSR-RHCR. It does not modify or depend on a working-tree copy of the accepted repository. The integration adapters consume the original RCSR component posterior and RHCR planner through documented Python interfaces.

## Research implementation

The first implementation contains four connected stages:

1. **Joint posterior interface** — captures the exact/particle joint state distribution of each RCSR interaction component. Correlations inside a component are retained. The factorization across disconnected components is explicit and matches the component decomposition used by RCSR.
2. **Joint Belief Predictive Rollout (JBPR)** — samples complete joint states from the posterior, rolls candidate RHCR references through the deployed graph tracker and ordered joint safety filter, and estimates trajectory-level conflict probabilities.
3. **Risk-weighted conflict graph** — turns pairwise trajectory risk, first-conflict time, and predicted intervention burden into repair components.
4. **Risk-aware local repair and adaptive commitment** — replans only risk-connected UAV groups while reserving unaffected paths, validates repairs, and selects the longest candidate execution prefix that satisfies a fleet-level risk budget.

The prediction model intentionally starts with the same fixed deviation probability as the RCSR baseline. This isolates the contribution of predictive coordination. Online action-conditioned execution-model learning and mixed-age joint smoothing are follow-on research, not silently mixed into this first implementation.

## Installation

Requires Python 3.10+ and NumPy.

    python -m pip install -e ".[test]"
    pytest -q

## Minimal use

    import numpy as np
    from bpc_rhcr import (
        ComponentFactor, JointBelief, JointBeliefPredictor,
        AdaptiveCommitmentController, BPCController,
    )

    belief = JointBelief(
        agent_count=2,
        factors=(
            ComponentFactor.from_mapping(
                (0, 1),
                {
                    ((0, 0), (2, 0)): 0.5,
                    ((0, 1), (2, 1)): 0.5,
                },
            ),
        ),
    )

    buildings = np.zeros((8, 8), dtype=bool)
    predictor = JointBeliefPredictor(buildings, deviation_probability=0.25, samples=2048)
    paths = [
        [(0, 0), (1, 0), (2, 0), (3, 0)],
        [(2, 0), (1, 0), (0, 0), (0, 1)],
    ]
    risk = predictor.predict(belief, paths, horizon=3)
    decision = AdaptiveCommitmentController(
        candidate_horizons=(1, 2, 3), risk_budget=0.10
    ).choose(risk)
    print(decision.selected_horizon)

See docs/INTEGRATION.md for attaching the posterior-capture mixin to the original Component + Task-History estimator and using the RHCR local-planner adapter without changing the RCSR repository.

## Risk semantics

JBPR reports **pre-filter conflict-attempt risk**: the probability that at least one pair attempts a vertex conflict, edge swap, entry into a start-occupied cell, or diagonal crossing during a committed prefix. Expected conflict counts use one event per pair and step. Safety-filter intervention probability and expected intervened UAV-steps are separate metrics. Continuous collision and near-miss claims require a continuous dynamics evaluation.

The risk curve is estimated from the same sampled trajectories for every prefix, so cumulative conflict probability is nondecreasing with prefix length.

## Research protocol

Use the original RCSR seeds for integration and development checks only. Freeze thresholds before running new held-out seeds. Compare against the accepted RCSR-RHCR implementation with identical maps, tasks, communication traces, and random tapes. Report paired seed-level confidence intervals, calibration of predicted risk, planning runtime, throughput, P90 response time, start error, interventions, and physical collision/near-miss outcomes separately.

See [the formal experiment protocol](docs/formal-experiment.md) for the A0–A5 configurations, frozen seed panel, metric definitions, and reproduction commands.

## Scope

This is a research implementation, not certified flight-control software.
