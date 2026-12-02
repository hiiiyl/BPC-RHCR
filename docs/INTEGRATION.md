# Integration with the accepted RCSR-RHCR implementation

BPC-RHCR is a separate repository. The adapters import the original RCSR package at runtime and do not write to, patch files in, or create branches in that repository.

## 1. Install both packages

Install BPC-RHCR in editable mode:

    python -m pip install -e ".[test]"

Expose the original experiment simulator package to Python. From a local checkout of RCSR-RHCR, the required source path is:

    <RCSR-RHCR checkout>/experiments/simulator/src

Set PYTHONPATH to include that directory. The original repository remains unchanged.

## 2. Capture the Component + Task-History joint posterior

The accepted RCSR implementation calculates exact or particle joint-state mappings for each interaction component, then marginalizes those mappings for the legacy return value. The capture mixin intercepts those mappings before marginalization.

    from urban_lifelong_planning.task_history import TaskHistoryComponentEstimator
    from bpc_rhcr.joint_posterior import capturing_estimator_class

    BPCTaskHistoryEstimator = capturing_estimator_class(TaskHistoryComponentEstimator)
    estimator = BPCTaskHistoryEstimator(buildings, 0.25, 256)

    # The same call signature and public task evidence as the original estimator.
    legacy_estimate = estimator.estimate(
        messages, paths_by_agent, actions_by_agent, current_step,
        history_conditioning=True,
        active=active_notices,
        completed=completed_notices,
        assignments=assignments,
        service_radius=service_radius,
    )
    joint_belief = estimator.get_joint_belief()

The mixin preserves the full joint state support inside each component. Disconnected components remain separate factors, matching the RCSR conservative interaction-component decomposition. Sampling the factorized belief independently samples one joint state per disconnected component; it does not independently sample UAV marginals inside a component.

## 3. Capture the estimator created internally by the original episode runner

The original revision runner imports TaskHistoryComponentEstimator inside run_episode. For a one-process development run, the context manager temporarily replaces that imported class:

    from urban_lifelong_planning.revision_experiment import EpisodeSpec, run_episode
    from bpc_rhcr.integrations.rcsr_component import capture_task_history_posterior

    with capture_task_history_posterior() as Capture:
        summary, tasks, planning = run_episode(spec, tape_path)
        estimator = Capture.last_instance
        joint_belief = estimator.get_joint_belief()

The patch is process-local and is restored when the context exits. Use the original runner's one-process-per-episode isolation. If history conditioning has zero likelihood, the default getter retains RCSR's same-cycle unconditioned posterior. The conditioned getter has a value only after successful conditioning at the current planning step.

## 4. Use the original RHCR space-time solver for local repair

    from bpc_rhcr.integrations import RHCRLocalPlannerAdapter

    local_planner = RHCRLocalPlannerAdapter(
        goal_radius=1.0,
        forbid_following=False,
    )

    # Pass local_planner to BPCController.plan_cycle(...).
    # It uses ReservationTable, SpaceTimePrioritizedPlanner and
    # validate_joint_paths from the original RHCR module at runtime.

For each risk-connected component, the adapter reserves all unaffected paths, replans only the selected UAV subset, and validates the complete path family before returning it. If a component search fails, blocker IDs are returned so the repair engine can expand the component. If no expansion succeeds, the original globally planned path family is retained.

## 5. One complete planning cycle

    import numpy as np
    from bpc_rhcr import (
        AdaptiveCommitmentController,
        BPCController,
        JointBeliefPredictor,
        RiskAwareLocalRepair,
    )
    from bpc_rhcr.integrations import RHCRLocalPlannerAdapter

    predictor = JointBeliefPredictor(
        buildings, deviation_probability=0.25, samples=4096, seed=9173
    )
    repair = RiskAwareLocalRepair(
        predictor,
        risk_threshold=0.05,
        intervention_threshold=0.10,
    )
    controller = BPCController(
        predictor,
        AdaptiveCommitmentController((1, 2, 4, 6, 8), risk_budget=0.05),
        repair_engine=repair,
    )
    local_planner = RHCRLocalPlannerAdapter(goal_radius=1.0)

    result = controller.plan_cycle(
        buildings=buildings,
        starts=reconstructed_starts,
        goals=assigned_goals,
        belief=joint_belief,
        rhcr_planner=original_rhcr_planner,
        local_planner=local_planner,
    )

    # References are UAV-major and holds are step-major.
    for references, holds in zip(zip(*result.command_references()), result.issued_holds):
        # At dispatch, record the reference indices and holds in the command ledger.
        env._execute_controlled_step(list(references), 0.25, hold_mask=list(holds))

The controller models the synchronized discrete Task-History branch with
nominal waypoint indices. Supply the RCSR goal-release mask when it is valid
for the candidate's analyzed prefix. Wait fallbacks remain explicit holds.
A repaired moving path no longer inherits release from its former wait path.
The optional forward-index controller needs its own reference-selection integration.

When using RCSR's no-following option, configure the local adapter with the
same option. BPC validates accepted local repairs against the global planner's
following rule. Explicit BPC graph thresholds apply to both the initial risk
graph and local repair. With a repair engine configured, its thresholds supply
the defaults.

The risk budget and graph thresholds are development hyperparameters. Calibrate them on development seeds, freeze them, and evaluate on new held-out seeds. The default values are executable starting points, not validated safety thresholds.
