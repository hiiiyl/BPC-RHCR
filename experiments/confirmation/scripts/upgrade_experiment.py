"""Paired validation and matched service-prefix diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
import importlib.metadata
import json
import platform
from pathlib import Path
from time import perf_counter, process_time

from bootstrap_upgrade import ROOT, activate_upstream

activate_upstream(verify=False)

import numpy as np

from bpc_rhcr import ComponentFactor, JointBelief
from bpc_rhcr.continuous_risk import (
    ContinuousRiskPredictor, DelayedTelemetry, DynamicsConfig, IssuedCommand,
    integrate_waypoints, reconstruct_dynamics,
)
from bpc_rhcr.dynamics_controller import DynamicsAwareBPCController, DynamicsAwareConfig
from bpc_rhcr.fast_rollout import CompiledJointBeliefPredictor
from bpc_rhcr.progress_repair import ProgressRepairConfig
from bpc_rhcr.service_prefix_controller import ServicePrefixConfig, ServicePrefixController
from bpc_rhcr.upgraded_controller import UpgradeConfig, UpgradedController
from bpc_rhcr.confidence_risk import stream_seed
from bpc_rhcr.recurrence import InteractionHistory, build_receipt
from bpc_rhcr.integrations import RHCRLocalPlannerAdapter
from bpc_rhcr.integrations.posterior_allocator import PosteriorServiceAllocator
from bpc_rhcr.integrations.paired_allocator import PairedServiceAllocator
from formal_experiment import Capture, ObservedTapeEnv, config_for, notice
from upgrade_baselines import (
    RCSRBaselineCommands, frozen_a5_decision, forecast_commands, RCSR_REVISION, A5_REVISION,
)
from urban_lifelong_planning.delayed_state_channel import DelayedStateChannel
from urban_lifelong_planning.formal_random_tape import build_tape, load_tape, write_tape
from urban_lifelong_planning.revision_experiment import supported_euclidean_medoid
from urban_lifelong_planning.rhcr_adapted import (
    IssuedPathAction, PlanningFailure, RHCRAdapted, RHCRConfig, select_joint_starts,
)
from urban_lifelong_planning.task_history import history_for_control


ARMS = {
    "RCSR": "Complete upstream Task-History + goal release + support_separated_forward_v1 + fixed two steps",
    "A5": "Frozen A5 at 2177a2a: first-step risk, short repair and dispatch",
    "A6": "Task-conditioned multi-step progress repair and commitment, continuous-risk ablation",
    "DA": "Multi-step progress repair + causal position/velocity particles + swept continuous risk",
    "DP": "DA with posterior expected service-region assignment",
    "DG": "Posterior service allocation and unchanged physical budget with a 0.25 pre-filter conflict threshold",
}
DEFAULT_ARMS = tuple(ARMS)
ARMS.update({
    "RCSR-Alloc": "Complete RCSR with posterior expected service-region assignment",
    "SP": "Paired first-service command selection on the RCSR allocator",
    "SP-Gated": "Paired first-service command selection with conservative posterior assignment changes",
    "SP-Alloc": "Paired first-service command selection with posterior expected service-region assignment",
    "SP-Guard": "RCSR commands with the same physical observation, risk budgets and brake-only recovery",
})
SERVICE_ARMS = frozenset(("SP", "SP-Alloc", "SP-Guard", "SP-Gated"))
DYNAMICS_ARMS = frozenset(("DA", "DP", "DG"))
ALLOCATOR_ARMS = frozenset(("DP", "DG", "RCSR-Alloc", "SP-Alloc"))
RCSR_ARMS = frozenset(("RCSR", "RCSR-Alloc"))
UPGRADED_ARMS = frozenset(("Guard","GuardAlloc","PrefixOnly","NoRisk","WithoutRACE","RACE"))
PAIRED_ARMS = frozenset(("SP-Gated","AllocationOnly","GuardAlloc","NoRisk","WithoutRACE","RACE"))
V3_ARMS = frozenset(("Selective", "Supervised", "NominalV3"))
PAIRED_ARMS |= V3_ARMS
SERVICE_ARMS |= UPGRADED_ARMS | V3_ARMS
RCSR_ARMS |= {"AllocationOnly"}


class ReceiptTapeEnv(ObservedTapeEnv):
    def _resolve_moves(self, proposals):
        endpoints = super()._resolve_moves(proposals)
        self.intervened = tuple(p != q for p,q in zip(proposals,endpoints))
        return endpoints



class SweptPhysicalReplay:
    """Shared actuator evaluation for every arm, with inspectable event traces.

    Physical state follows accepted grid endpoints and does not determine grid
    task completion. Only delayed copies reach the DA controller. This is a
    hybrid grid benchmark with a physical actuator evaluation, not a complete
    continuous task-service environment.
    """

    def __init__(self, env, config=None):
        self.config = config or DynamicsConfig()
        self.buildings = env.building_mask
        self.positions = (np.asarray(env.positions, float) + .5) * self.config.cell_size
        self.velocities = np.zeros_like(self.positions)
        self.left, self.right = np.triu_indices(len(env.positions), 1)
        self.active_collisions = np.zeros(len(self.left), bool)
        self.active_close = np.zeros(len(self.left), bool)
        self.close_had_collision = np.zeros(len(self.left), bool)
        self.active_obstacles = np.zeros(len(env.positions), bool)
        self.active_boundaries = np.zeros(len(env.positions), bool)
        self.events = Counter()
        self.event_trace = []
        self.snapshots = [self.snapshot(0, env.positions)]

    def snapshot(self, step, grid_positions):
        return DelayedTelemetry(step, tuple(grid_positions), self.positions, self.velocities)

    def execute(self, step, grid_endpoints, holds):
        physical = integrate_waypoints(
            self.positions, self.velocities, grid_endpoints, holds, self.buildings,
            self.config, return_trace=True,
        )
        for substep, trace in enumerate(physical.trace, 1):
            collision, close = trace.pair_contacts, trace.pair_close
            new_contacts = collision & ~self.active_collisions
            closed_near = self.active_close & ~close & ~self.close_had_collision
            new_obstacles = trace.obstacles & ~self.active_obstacles
            new_boundaries = trace.boundaries & ~self.active_boundaries
            self.events["physical_pair_contacts"] += int(new_contacts.sum())
            self.events["physical_pair_near_misses"] += int(closed_near.sum())
            self.events["physical_building_contacts"] += int(new_obstacles.sum())
            self.events["physical_boundary_contacts"] += int(new_boundaries.sum())
            if new_contacts.any() or closed_near.any() or new_obstacles.any() or new_boundaries.any():
                self.event_trace.append({
                    "step": step, "substep": substep,
                    "contacts": [[int(self.left[k]), int(self.right[k])] for k in np.flatnonzero(new_contacts)],
                    "closed_near_misses": [[int(self.left[k]), int(self.right[k])] for k in np.flatnonzero(closed_near)],
                    "obstacles": list(map(int, np.flatnonzero(new_obstacles))),
                    "boundaries": list(map(int, np.flatnonzero(new_boundaries))),
                    "positions": trace.positions.tolist(), "velocities": trace.velocities.tolist(),
                    "grid_targets": [list(p) for p in grid_endpoints], "holds": list(holds),
                })
            self.close_had_collision = (self.close_had_collision & close) | collision
            self.active_collisions, self.active_close = collision, close
            self.active_obstacles, self.active_boundaries = trace.obstacles, trace.boundaries
        self.positions, self.velocities = physical.positions, physical.velocities
        self.snapshots.append(self.snapshot(step + 1, grid_endpoints))
        self.step_close_pairs = set(map(int, np.flatnonzero(physical.pair_close)))
        self.step_contact_pairs = set(map(int, np.flatnonzero(physical.pair_contacts)))
        return {
            "contact": bool(physical.pair_contacts.any()),
            "close": bool(physical.pair_close.any()),
            "obstacle": bool(physical.obstacles.any()),
            "boundary": bool(physical.boundaries.any()),
            "unsafe": bool(physical.pair_close.any() or physical.obstacles.any() or physical.boundaries.any()),
        }


def warm_kernels():
    grid = np.zeros((3, 3), bool)
    belief = JointBelief(1, (ComponentFactor.from_mapping((0,), {((0, 0),): 1.}),))
    CompiledJointBeliefPredictor(grid, samples=1).predict(belief, (((0, 0), (1, 0)),))
    integrate_waypoints(np.array([[[.5, .5]]]), np.zeros((1, 1, 2)),
                        np.array([[[1, 0]]]), (False,), grid)
    physical_belief = reconstruct_dynamics(
        grid, DelayedTelemetry(0, ((0, 0),), ((.5, .5),), ((0., 0.),)), (), 0,
        samples=1,
    )
    ContinuousRiskPredictor(grid, physical_belief, ((2, 0),)).evaluate(
        (((0, 0), (1, 0)),), ((False,),), 1,
    )


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported experiment record type: {type(value).__name__}")


def _validate_issued_ledger(paths, selected, indices, references, holds):
    """Prove the observer can replay exactly the chosen references."""
    if selected < 1 or not (selected == len(indices) == len(references) == len(holds)):
        raise ValueError("issued prefix dimensions do not match the command ledger")
    for step_indices, step_references, step_holds in zip(indices, references, holds):
        if not (len(paths) == len(step_indices) == len(step_references) == len(step_holds)):
            raise ValueError("one indexed command per UAV per execution step is required")
        for path, index, reference in zip(paths, step_indices, step_references):
            if not 0 <= index < len(path) or tuple(path[index]) != tuple(reference):
                raise ValueError("issued reference does not match its waypoint index")


def run_episode(seed, fleet, delay, arm, steps, tape_path, samples=128, *,
                controller_config=None, record_commands=False, service_config=None,
                shadow_service=False, quality=False, handoff_step=None):
    requested_arm=arm
    if handoff_step is not None:
        if arm not in V3_ARMS or not quality:
            raise ValueError("handoff requires a V3 policy and delayed receipts")
        arm="RACE"
    cfg = controller_config or DynamicsAwareConfig()
    if arm == "DG":
        cfg = replace(cfg, repair=replace(cfg.repair, discrete_budget=.25))
    setup = config_for(seed, fleet, steps)
    env = (ReceiptTapeEnv if quality else ObservedTapeEnv)(setup, tape_path)
    if arm in UPGRADED_ARMS and not quality:
        raise ValueError("upgraded policies require timestamped receipts")
    receipts = deque()
    interaction = InteractionHistory()
    initial_ids = set(env.target_pool.active)
    original_allocator = env.allocator
    physical = SweptPhysicalReplay(env, cfg.dynamics)
    channel = DelayedStateChannel(fleet, delay)
    channel.bootstrap(env._state_messages(0, 0))
    estimator = Capture(env.building_mask, .25, 256)
    predictor = CompiledJointBeliefPredictor(env.building_mask, samples=samples)
    nominal = RHCRAdapted(RHCRConfig(planning_window=8, execution_horizon=2), goal_radius=setup.goal_radius)
    local = RHCRLocalPlannerAdapter(goal_radius=setup.goal_radius)
    baseline = RCSRBaselineCommands(env.building_mask)
    control = DynamicsAwareBPCController(predictor, replace(cfg, use_continuous_risk=arm in DYNAMICS_ARMS))
    service = None
    shadow_baseline = None
    if arm in SERVICE_ARMS or shadow_service:
        service_cfg = service_config or ServicePrefixConfig(samples=samples, dynamics_samples=cfg.dynamics_samples,
                                                            dynamics=cfg.dynamics)
        if arm in V3_ARMS:
            service_cfg = replace(service_cfg, late_recovery=True, min_residual_gain=.125)
        service = ServicePrefixController(env.building_mask, service_cfg, goal_radius=setup.goal_radius)
        if arm in UPGRADED_ARMS:
            service_cfg = service_config or UpgradeConfig()
            service = UpgradedController(env.building_mask, replace(service_cfg, seed=stream_seed(service_cfg.seed,seed,0),
                                         use_physical_risk=arm != "NoRisk"),
                                         goal_radius=setup.goal_radius)
    if shadow_service and arm not in RCSR_ARMS and arm not in SERVICE_ARMS:
        # Keep the observational forward controller's cache outside timed control.
        shadow_baseline = RCSRBaselineCommands(env.building_mask)
    ledger_paths, ledgers = [{} for _ in range(fleet)], [[] for _ in range(fleet)]
    commands, cycles, command_trace = [], [], []
    wait_ages = [0] * fleet
    warm_kernels()

    for plan_id in range(1, steps + 1):
        now = env.step_id
        if now == steps:
            break
        if handoff_step is not None and now >= handoff_step and arm=="RACE":
            arm=requested_arm
            service_cfg=ServicePrefixConfig(late_recovery=True,min_residual_gain=.125)
            service=ServicePrefixController(env.building_mask,service_cfg,goal_radius=setup.goal_radius)
        started, cpu_started = perf_counter(), process_time()
        channel.deliver(now)
        messages = channel.planner_states(now)
        anchor = max(0, now - delay)
        while receipts and receipts[0].step <= anchor:
            interaction.observe(receipts.popleft(),delivered_through=anchor)
        if any(message.timestamp != anchor for message in messages):
            raise AssertionError("unexpected common delayed telemetry timestamp")
        prior = estimator.estimate(messages, ledger_paths, ledgers, now)
        estimate, history = history_for_control(
            estimator, prior, messages, ledger_paths, ledgers, now,
            active=tuple(map(notice, env.target_pool.active.values())),
            completed=tuple(map(notice, env.target_pool.completed)),
            assignments=dict(env.assignments), service_radius=setup.goal_radius,
        )
        belief = estimator.get_joint_belief()
        distributions = [dict(items) for items in estimate.distributions]
        starts = [supported_euclidean_medoid(items) for items in distributions]
        failed = False
        try:
            if len(set(starts)) != fleet:
                starts = select_joint_starts(distributions, env.building_mask)
        except PlanningFailure:
            failed = True
        if arm in PAIRED_ARMS:
            env.allocator = PairedServiceAllocator(
                original_allocator, belief, distributions, setup.goal_radius, seed=predictor.seed,
            )
        if arm in ALLOCATOR_ARMS:
            env.allocator = PosteriorServiceAllocator(distributions, setup.goal_radius)
        env._allocate_idle([message.position for message in messages])
        goals = [env.target_pool.active[env.assignments[i]].position if i in env.assignments
                 else starts[i] for i in range(fleet)]
        if not failed:
            try:
                paths = tuple(tuple(path) for path in nominal.plan(env.building_mask, starts, goals))
            except PlanningFailure:
                failed = True
        if failed:
            # Use a supported collision-free complete joint state if marginal
            # start selection itself failed. Explicit hold does not need a route.
            if arm in (DYNAMICS_ARMS | SERVICE_ARMS | {"A6"}) and len(set(starts)) != fleet:
                starts = list(belief.sample(1, np.random.default_rng(predictor.seed))[0])
            paths = tuple((point, point) for point in starts)
        old_paths = paths
        fallback = failed or bool(nominal.last_plan_fallback)
        prior_holds = predictor._prepare_holds(paths, min(4, len(paths[0]) - 1), None, None)
        reasons, accepted, attempts = {}, (), 0
        physical_forecast, model_feasible, diagnostics = None, None, {}
        original_commands = None
        if arm in RCSR_ARMS or arm in SERVICE_ARMS:
            original_commands = baseline.choose(distributions, goals, paths, env.assignments,
                                                failed=failed, planner_fallback=fallback)
        if arm in RCSR_ARMS:
            decision = original_commands
            selected, holds, indices, references = (
                decision.selected_horizon, decision.holds, decision.indices, decision.references)
            risks, raw_risk, repaired_first = None, None, None
            diagnostics = dict(decision.diagnostics)
        elif arm in SERVICE_ARMS:
            plan_args = dict(
                belief=belief, paths=paths, goals=goals, assigned=tuple(env.assignments),
                baseline=original_commands, telemetry=physical.snapshots[anchor],
                commands=tuple(commands), now=now, planner_fallback=fallback,
                guard_only=arm in ("SP-Guard","Guard","GuardAlloc"),
            )
            if arm in UPGRADED_ARMS:
                active = interaction.active() if arm=="RACE" else ()
                component = next((c for c in active if all(env.assignments.get(i)==t for i,t in zip(c.members,c.tasks))),None)
                decision = service.dispatch(**plan_args,component=component)
                paths = service.issued_paths
                if component is not None:
                    interaction.attempt(component,now)
            else:
                decision = service.plan(**plan_args)
                if arm in ("Selective","Supervised"):
                    from bpc_rhcr.supervised_exit import select
                    decision, paths = select(decision,plan_args,interaction,env.building_mask,cfg.dynamics,
                                             stream_seed(service_cfg.seed,seed,0),arm=="Supervised")
            selected, holds, indices, references = (
                decision.selected_horizon, decision.holds, decision.indices, decision.references)
            _validate_issued_ledger(paths, selected, indices, references, holds)
            risks, raw_risk, repaired_first = decision.discrete_risks, None, decision.discrete_risks[1]
            if "incumbent_prefilter_probability" in decision.diagnostics:
                raw_risk = decision.diagnostics["incumbent_prefilter_probability"]
            else:
                raw_risk = repaired_first
            attempts = decision.candidates_evaluated
            accepted = (decision.changed_agents,) if decision.changed_agents else ()
            reasons = dict(decision.diagnostics.get("repair_reasons", {}))
            physical_forecast, model_feasible = decision.continuous_forecast, decision.feasible
            diagnostics = dict(original_commands.diagnostics) | dict(decision.diagnostics)
        elif arm == "A5":
            decision = frozen_a5_decision(
                predictor, belief, paths, starts, goals, local,
                assigned=env.assignments, failed=failed,
                planner_fallback=fallback, samples=samples,
            )
            paths, selected, holds = decision.paths, decision.selected_horizon, decision.holds
            indices, references = decision.indices, decision.references
            risks, raw_risk, repaired_first = decision.risks, decision.raw_first_risk, decision.repaired_first_risk
            accepted, attempts, reasons = decision.accepted, decision.attempts, decision.reasons
        elif arm == "A6" or arm in DYNAMICS_ARMS:
            decision = control.refine_paths(
                paths=paths, starts=starts, goals=goals, belief=belief,
                telemetry=physical.snapshots[anchor] if arm in DYNAMICS_ARMS else None,
                commands=commands, now=now, local_planner=local,
                assigned=env.assignments, wait_ages=wait_ages, planner_fallback=fallback,
                forbid_following=nominal.forbid_following,
            )
            paths, selected, holds = decision.paths, decision.selected_horizon, decision.issued_holds
            references = decision.command_references()
            indices = tuple((j,) * fleet for j in range(1, selected + 1))
            risks = decision.discrete_risks
            raw_risk = decision.repair.before_scores[1].discrete_risk
            repaired_first = risks[1]
            accepted, attempts, reasons = (decision.repair.accepted,
                decision.repair.evaluations - 1, decision.repair.reasons)
            model_feasible, diagnostics = decision.feasible, dict(decision.diagnostics)
            physical_forecast = decision.continuous_forecast
        else:
            raise ValueError(f"unknown arm {arm}")
        planning_ms = (perf_counter() - started) * 1000
        planning_cpu_ms = (process_time() - cpu_started) * 1000
        if risks is None:
            # Complete RCSR can select a later waypoint. Evaluate the issued
            # references directly rather than pretending those are unit paths.
            risks = forecast_commands(predictor, belief, references, holds)
            raw_risk = risks[1]
        shadow = None
        if arm in PAIRED_ARMS:
            diagnostics["allocation"] = dict(env.allocator.diagnostics)
        if shadow_service:
            if original_commands is None:
                original_commands = shadow_baseline.choose(
                    distributions, goals, old_paths, env.assignments,
                    failed=failed, planner_fallback=fallback,
                )
            shadow = service.score_shadow(
                belief=belief, paths=old_paths, goals=goals, assigned=tuple(env.assignments),
                baseline=original_commands, telemetry=physical.snapshots[anchor],
                commands=tuple(commands), now=now, planner_fallback=fallback,
            )
            shadow["telemetry_step"] = anchor
        track_service = shadow_service or arm in SERVICE_ARMS
        first_service = {} if track_service else None
        tasked_agents = tuple(env.assignments) if track_service else ()
        issued = min(selected, steps - now)
        error = float(np.linalg.norm(np.asarray(starts) - np.asarray(env.positions), axis=1).mean())
        for i, path in enumerate(paths):
            ledger_paths[i][plan_id] = path
        reached, actual, physical_actual, kinds = [0] * fleet, [], [], Counter()
        close_pairs, contact_pairs, near_outcome = set(), set(), {}
        for j in range(issued):
            refs, step_holds, selected_indices = references[j], holds[j], indices[j]
            start_step = env.step_id
            commands.append(IssuedCommand(start_step, refs, step_holds))
            for i in range(fleet):
                ledgers[i].append(IssuedPathAction(start_step + 1, plan_id, selected_indices[i], step_holds[i]))
            previous = tuple(env.positions)
            if quality:
                task_ids = tuple(env.assignments.get(i) for i in range(fleet))
            env._execute_controlled_step(list(refs), .25, hold_mask=list(step_holds))
            if track_service:
                for i in tasked_agents:
                    if i not in env.assignments:
                        first_service.setdefault(i, j + 1)
            physical_actual.append(physical.execute(start_step, env.positions, step_holds))
            if quality:
                close_pairs.update(physical.step_close_pairs)
                contact_pairs.update(physical.step_contact_pairs)
                near_outcome[j+1] = int(bool(close_pairs-contact_pairs))
                receipt = build_receipt(env.building_mask,setup.goal_radius,env.step_id,previous,env.positions,
                                        refs,step_holds,env.intervened,{e.agents for e in env.last_pre_filter},
                                        goals,task_ids)
                receipts.append(receipt)
            actual.append(bool(env.last_pre_filter))
            if j == 0:
                kinds.update({event.kind for event in env.last_pre_filter})
            for i in range(fleet):
                # Fairness debt uses known issued holds only, never current
                # undisclosed grid movement. Delayed state informs the belief.
                wait_ages[i] = wait_ages[i] + 1 if step_holds[i] else 0
                if not step_holds[i] and env.positions[i] == refs[i]:
                    reached[i] = selected_indices[i]
            attained = env._state_messages(env.step_id, j + 1, plan_id, reached)
            channel.send(attained)
            channel.deliver(env.step_id)
            if record_commands:
                command_trace.append({"step": start_step, "references": refs, "holds": step_holds,
                                      "indices": selected_indices, "before": previous, "after": env.positions})
                if quality:
                    command_trace[-1].update(receipt=asdict(receipt), completed_agents=[i for i,t in enumerate(task_ids)
                                              if t is not None and env.assignments.get(i)!=t],
                                             unsafe=physical_actual[-1]["unsafe"], grid_conflict=actual[-1])
        for i, message in enumerate(messages):
            ledgers[i] = [action for action in ledgers[i] if action.timestamp > message.timestamp]
            needed = {action.path_id for action in ledgers[i]} | {message.path_id, plan_id}
            ledger_paths[i] = {key: value for key, value in ledger_paths[i].items() if key in needed}
        commands = [command for command in commands if command.step >= anchor]
        observed = {h: int(any(actual[:h])) for h in range(1, issued + 1)}
        continuous_risks = ({h: asdict(physical_forecast.at(h)) for h in range(1, max(physical_forecast.horizons) + 1)}
                            if physical_forecast else {})
        # Tuple keys cannot be serialized as JSON object keys.
        for row in continuous_risks.values():
            row["pair_risks"] = [{"agents": pair, "risk": value} for pair, value in row["pair_risks"].items()]
        policy_budget = (.05 if arm in RCSR_ARMS or arm == "A5" else
                         service.config.discrete_budget if arm in SERVICE_ARMS else cfg.repair.discrete_budget)
        cycle = {
            "step": now, "selected": selected, "issued": issued,
            "raw_first_risk": raw_risk, "repaired_first_risk": repaired_first,
            "risk": risks, "outcome": observed,
            "over_budget": risks[selected] > .05,
            "policy_discrete_budget": policy_budget,
            "planning_cpu_ms": planning_cpu_ms, "planning_ms": planning_ms,
            "start_error": error, "repair_attempts": attempts, "repairs_accepted": len(accepted),
            "repair_reasons": reasons, "first_kinds": dict(kinds),
            "reconstruction_fallback": history["conditioning_fallback_count"],
            "nominal_fallback": fallback,
            "extra_holds": sum(new and not base for new, base in zip(holds[0], prior_holds[0])),
            "all_first_holds": all(holds[0]), "first_pre_filter_conflict": observed[1],
            "model_budget_feasible": model_feasible, "diagnostics": diagnostics,
            "continuous_risk": continuous_risks,
            "continuous_outcome": {h: {kind: int(any(row[kind] for row in physical_actual[:h]))
                                         for kind in ("contact", "close", "obstacle", "boundary", "unsafe")}
                                   for h in range(1, issued + 1)},
            "telemetry_step": anchor if arm in DYNAMICS_ARMS or arm in SERVICE_ARMS else None,
        }
        if track_service:
            cycle["actual_first_service"] = {"assigned": list(tasked_agents), "first_service_step": first_service}
        if quality:
            cycle["latest_receipt"] = interaction.rows[-1].step if interaction.rows else 0
            for h, value in near_outcome.items():
                cycle["continuous_outcome"][h]["near"] = value
        if shadow is not None:
            cycle["shadow_service"] = shadow
        cycles.append(cycle)
    summary = env.summary()
    completed = env.target_pool.completed
    responses = [task.completion_step - task.release_step for task in completed]
    completed_initial = {task.target_id: task for task in completed if task.target_id in initial_ids}
    warmup = min(100, steps // 10)
    output = {
        "arm": arm, "seed": seed, "fleet": fleet, "delay": delay, "steps": steps,
        "samples": samples, "tape_sha256": env.tape["metadata"]["payload_sha256"],
        "throughput": summary["throughput"], "responses": responses,
        "unfinished_ages": [steps - task.release_step for task in env.target_pool.active.values()],
        "p90_response_time": float(np.percentile(responses, 90)) if responses else None,
        "safety_interventions": summary["safety_intervention_count"],
        "grid_collisions": summary["collision_count"],
        **{key: physical.events[key] for key in ("physical_pair_contacts", "physical_pair_near_misses",
             "physical_building_contacts", "physical_boundary_contacts")},
        "open_contact_free_close_approaches": int((physical.active_close & ~physical.close_had_collision).sum()),
        "steady_state_throughput": sum(task.completion_step > warmup for task in completed) / (steps - warmup),
        "initial_cohort_completion_fraction": len(completed_initial) / len(initial_ids),
        "initial_cohort_restricted_wait": sum(completed_initial[i].completion_step if i in completed_initial else steps
                                               for i in initial_ids) / len(initial_ids),
        "cycles": cycles, "physical_event_trace": physical.event_trace,
    }
    if record_commands:
        output["commands"] = command_trace
    return output


def run_condition(spec):
    (seed, fleet, delay, steps, samples, directory, arms, config, record_commands,
     service_config, shadow_service) = spec
    output = Path(directory)
    tape = output / "tapes" / f"n{fleet}_s{seed}.json"
    # Rotate execution order deterministically to balance systematic cache/order
    # effects in measured CPU time; exogenous tapes are identical across arms.
    offset = (seed + fleet + delay) % len(arms)
    order = [*arms[offset:], *arms[:offset]]
    for arm in order:
        path = output / "episodes" / f"n{fleet}_d{delay}_s{seed}_{arm}.json"
        if path.exists():
            continue
        data = run_episode(seed, fleet, delay, arm, steps, tape, samples,
                           controller_config=config, record_commands=record_commands,
                           service_config=service_config, shadow_service=shadow_service)
        data["protocol_sha256"] = sha256((output / "protocol.json").read_bytes()).hexdigest()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, separators=(",", ":"), default=_json_scalar), encoding="utf-8")
        temporary.replace(path)
    return seed, fleet, delay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--dynamics-samples", type=int, default=32)
    parser.add_argument("--progress-samples", type=int, default=32)
    parser.add_argument("--max-evaluations", type=int, default=17)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(72000, 72030)))
    parser.add_argument("--fleets", type=int, nargs="+", default=[6, 12, 18])
    parser.add_argument("--delays", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--record-commands", action="store_true")
    parser.add_argument("--shadow-service", action="store_true",
                        help="record matched forward, nominal and one-agent edit predictions outside dispatch and timing")
    parser.add_argument("--service-min-residual-gain", type=float)
    parser.add_argument("--service-late-recovery", action="store_true")
    parser.add_argument("--service-max-candidates", type=int, default=10)
    parser.add_argument("--service-min-gain", type=float, default=.025)
    parser.add_argument("--service-verify-samples", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1 or args.samples < 1 or args.workers < 1:
        parser.error("steps, samples and workers must be positive")
    if any(len(values) != len(set(values)) or not values for values in
           (args.seeds, args.fleets, args.delays, args.arms)):
        parser.error("experiment dimensions must be nonempty and unique")
    upstream, upstream_manifest = activate_upstream()
    config = DynamicsAwareConfig(
        repair=ProgressRepairConfig(max_evaluations=args.max_evaluations),
        dynamics_samples=args.dynamics_samples, progress_samples=args.progress_samples,
    )
    service_config = ServicePrefixConfig(
        samples=args.samples, dynamics_samples=args.dynamics_samples, dynamics=config.dynamics,
        max_candidates=args.service_max_candidates, min_service_gain=args.service_min_gain,
        min_residual_gain=args.service_min_residual_gain, late_recovery=args.service_late_recovery,
        verify_samples=args.service_verify_samples,
    )
    code = [*sorted((ROOT / "src/bpc_rhcr").rglob("*.py")),
            *sorted((ROOT / "scripts").glob("*.py")), ROOT / "config/upstream-rcsr.json"]
    manifest = {
        "version": ("service-prefix-v1" if args.shadow_service or SERVICE_ARMS.intersection(args.arms)
                    else "dynamics-upgrade-v1"), "seeds": args.seeds, "fleets": args.fleets,
        "delays": args.delays, "steps": args.steps, "samples": args.samples,
        "arms": args.arms, "arm_definitions": {a: ARMS[a] for a in args.arms}, "budget": .05,
        "controller_config": asdict(config), "record_commands": args.record_commands,
        "arm_discrete_budgets": dict(
            {name: service_config.discrete_budget for name in SERVICE_ARMS.intersection(args.arms)},
            **({"DG": .25} if "DG" in args.arms else {}),
        ),
        "service_prefix_config": asdict(service_config) if (
            args.shadow_service or SERVICE_ARMS.intersection(args.arms)) else None,
        "shadow_service": args.shadow_service,
        "workers": args.workers, "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "numba")},
        "frozen_a5_revision": A5_REVISION, "upstream_revision": RCSR_REVISION,
        "upstream_source_verified": True,
        "evaluation": "shared swept PD replay of filtered endpoints; grid-based task service; causal delayed physical telemetry for risk-aware controllers",
        "source_sha256": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in code},
        "upstream_source_sha256": {relative: sha256((upstream / relative).read_bytes()).hexdigest()
                                   for relative in upstream_manifest["git_blob_sha1"]},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text(encoding="utf-8")) != manifest:
        parser.error("saved protocol differs; use a new output directory after source/config changes")
    protocol.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "episodes").mkdir(exist_ok=True)
    for seed in args.seeds:
        for fleet in args.fleets:
            tape = args.output / "tapes" / f"n{fleet}_s{seed}.json"
            if tape.exists():
                metadata = load_tape(tape)[0]["metadata"]
                if (metadata["seed"], metadata["uav_count"], metadata["episode_steps"]) != (seed, fleet, args.steps):
                    raise ValueError("tape differs from requested protocol")
            else:
                write_tape(tape, build_tape(seed, config_for(seed, fleet, args.steps)))
    warm_kernels()
    cases = [(seed, fleet, delay, args.steps, args.samples, str(args.output), args.arms, config, args.record_commands,
              service_config, args.shadow_service)
             for seed in args.seeds for fleet in args.fleets for delay in args.delays]
    if args.workers == 1:
        for index, case in enumerate(cases, 1):
            print(index, len(cases), run_condition(case), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_condition, case) for case in cases]
            for index, future in enumerate(as_completed(futures), 1):
                print(index, len(cases), future.result(), flush=True)


if __name__ == "__main__":
    main()
