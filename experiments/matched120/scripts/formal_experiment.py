"""Paired, restartable BPC/RCSR closed-loop experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from hashlib import sha256
import platform
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from bpc_rhcr import AdaptiveCommitmentController, RiskAwareLocalRepair
from bpc_rhcr.fast_rollout import CompiledJointBeliefPredictor
from bpc_rhcr import capturing_estimator_class
from bpc_rhcr.integrations import RHCRLocalPlannerAdapter
from bpc_rhcr.motion import detect_conflict_events, validate_joint_paths
from bpc_rhcr.short_horizon import FirstStepRisk, choose_first_holds
from bpc_rhcr.short_repair import repair_first_prefix
from urban_lifelong_planning.continuous_dynamics import (
    ContinuousConfig, DoubleIntegrator, PDController, check_building_collision, grid_to_continuous,
)
from urban_lifelong_planning.delayed_state_channel import DelayedStateChannel
from urban_lifelong_planning.formal_random_tape import build_tape, load_tape, write_tape
from urban_lifelong_planning.formal_tape_env import FormalTapeCityEnv
from urban_lifelong_planning.lifelong_city_env import LifelongConfig
from urban_lifelong_planning.revision_experiment import supported_euclidean_medoid
from urban_lifelong_planning.rhcr_adapted import (
    IssuedPathAction, PlanningFailure, RHCRAdapted, RHCRConfig, select_joint_starts,
)
from urban_lifelong_planning.task_endpoint_conditioning import PublicTaskNotice
from urban_lifelong_planning.task_history import TaskHistoryComponentEstimator, history_for_control

ARMS = {
    "A0": "RCSR Task-History, nominal fixed two-step commitment",
    "A1": "BPC audited rollout and adaptive commitment, no local repair",
    "A2": "BPC audited rollout, original repair and adaptive commitment",
    "A3": "New first-step risk and dispatch, original path repair",
    "A4": "Audited risk and commitment, new short-prefix path repair",
    "A5": "New first-step risk, new short-prefix path repair and dispatch",
}
FORMAL_SEEDS = tuple(range(71000, 71030))
FLEETS = (6, 12, 18)
DELAYS = (2, 4, 6)
STEPS = 120
SAMPLES = 128
BUDGET = .05
Capture = capturing_estimator_class(TaskHistoryComponentEstimator)


class ObservedTapeEnv(FormalTapeCityEnv):
    """Observe raw offers at the original safety-filter boundary."""
    def _resolve_moves(self, proposals):
        self.last_pre_filter = detect_conflict_events(self.positions, proposals, self.step_id + 1)
        return super()._resolve_moves(proposals)


class PhysicalReplay:
    """Run the upstream PD actuator on issued, filtered waypoints in parallel."""
    def __init__(self, env):
        self.buildings = env.building_mask
        cfg = self.config = ContinuousConfig()
        self.pd = PDController(cfg)
        self.integrators = [DoubleIntegrator(grid_to_continuous(*p), (0., 0.), cfg) for p in env.positions]
        self.left, self.right = np.triu_indices(len(self.integrators), k=1)
        self.active_collisions = np.zeros(len(self.left), dtype=bool)
        self.active_close = self.active_collisions.copy()
        self.close_had_collision = self.active_collisions.copy()
        self.active_obstacles = np.zeros(len(self.integrators), dtype=bool)
        self.events = Counter()

    def execute(self, positions, holds):
        targets = [agent.pos if hold else grid_to_continuous(*point)
                   for agent, hold, point in zip(self.integrators, holds, positions)]
        for _ in range(self.config.substeps_per_planning_step):
            before = np.array([agent.pos for agent in self.integrators])
            for agent, target in zip(self.integrators, targets):
                agent.step(self.pd.control(agent.pos, agent.vel, target))
            after = np.array([agent.pos for agent in self.integrators])
            separation = before[self.left] - before[self.right]
            delta = after[self.left] - after[self.right] - separation
            denom = np.einsum("ij,ij->i", delta, delta)
            dot = np.einsum("ij,ij->i", separation, delta)
            fraction = np.clip(np.divide(-dot, denom, out=np.zeros_like(denom), where=denom > 0), 0, 1)
            closest = separation + fraction[:, None] * delta
            squared = np.einsum("ij,ij->i", closest, closest)
            collision = squared <= (2 * self.config.robot_radius) ** 2
            close = squared < .60 ** 2
            obstacles = np.array([check_building_collision(x, y, self.config.robot_radius,
                                 self.buildings, self.config.cell_size) for x, y in after])
            self.events["physical_pair_contacts"] += int((collision & ~self.active_collisions).sum())
            closed = self.active_close & ~close
            self.events["physical_pair_near_misses"] += int((closed & ~self.close_had_collision).sum())
            self.close_had_collision = (self.close_had_collision & close) | collision
            self.events["physical_building_contacts"] += int((obstacles & ~self.active_obstacles).sum())
            self.active_collisions = collision
            self.active_close = close
            self.active_obstacles = obstacles


def notice(task):
    return PublicTaskNotice(task.target_id, tuple(task.position), task.assigned_uav,
                            task.assignment_step, task.completion_step)


def config_for(seed, fleet, steps):
    return LifelongConfig(seed=seed, episode_steps=steps, num_drones=fleet,
                          active_targets=2 * fleet, initial_energy=1500.0)


def forecast(predictor, belief, paths, model, holds, horizon):
    rollout = predictor.predict(belief, paths, horizon=horizon, explicit_holds=holds)
    risks = {h: rollout.at(h).fleet_conflict_probability for h in range(1, horizon + 1)}
    if model is not None:
        empirical_first = risks[1]
        first = model.evaluate(tuple(path[1] for path in paths), holds[0])[0]
        # Preserve the exact first-step estimate and estimate additional risk
        # conditional on reaching the second step without a first-step event.
        for h in risks:
            conditional = ((risks[h] - empirical_first) / (1 - empirical_first)
                           if empirical_first < 1 else float(h > 1))
            risks[h] = first + (1 - first) * conditional
    return risks


def run_episode(seed, fleet, delay, arm, steps, tape_path, samples):
    setup = config_for(seed, fleet, steps)
    env = ObservedTapeEnv(setup, tape_path)
    physical = PhysicalReplay(env)
    channel = DelayedStateChannel(fleet, delay)
    channel.bootstrap(env._state_messages(0, 0))
    estimator = Capture(env.building_mask, .25, 256)
    predictor = CompiledJointBeliefPredictor(env.building_mask, samples=samples)
    nominal = RHCRAdapted(RHCRConfig(planning_window=8, execution_horizon=2), goal_radius=setup.goal_radius)
    local = RHCRLocalPlannerAdapter(goal_radius=setup.goal_radius)
    old_repair = RiskAwareLocalRepair(predictor)
    warm_belief = estimator.estimate(channel.planner_states(0), [{} for _ in range(fleet)],
                                    [[] for _ in range(fleet)], 0)
    del warm_belief
    predictor.predict(estimator.get_joint_belief(),
                      tuple((point, point) for point in env.positions), horizon=1, samples=1)
    selector = AdaptiveCommitmentController((1, 2, 4), BUDGET)
    ledger_paths = [{} for _ in range(fleet)]
    ledgers = [[] for _ in range(fleet)]
    cycles = []
    for plan_id in range(1, steps + 1):
        if env.step_id == steps:
            break
        now = env.step_id
        started = perf_counter()
        cpu_started = process_time()
        channel.deliver(now)
        messages = channel.planner_states(now)
        if any(m.timestamp != max(0, now - delay) for m in messages):
            raise AssertionError("unexpected delivered anchor")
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
        env._allocate_idle([m.position for m in messages])
        goals = [env.target_pool.active[env.assignments[i]].position if i in env.assignments
                 else starts[i] for i in range(fleet)]
        if not failed:
            try:
                paths = tuple(tuple(path) for path in nominal.plan(env.building_mask, starts, goals))
            except PlanningFailure:
                failed = True
        if failed:
            paths = tuple((p, p) for p in starts)
        old_paths = paths
        reasons = Counter()
        accepted = []
        repair_attempts = 0
        model = None
        if not failed and arm in ("A3", "A4", "A5"):
            model = FirstStepRisk(predictor, belief, goals, seed=predictor.seed, samples=samples)
        horizon = min(8, len(paths[0]) - 1)
        prior_holds = predictor._prepare_holds(paths, horizon, None, None)
        if failed:
            raw_risk = 0.
        elif model is not None:
            raw_risk = model.evaluate(tuple(path[1] for path in paths), prior_holds[0])[0]
        else:
            raw_risk = None

        audited_rollout = None
        if not failed and arm in ("A1", "A2", "A3"):
            audited_rollout = predictor.predict(belief, paths, horizon=horizon)
            if raw_risk is None:
                raw_risk = audited_rollout.at(1).fleet_conflict_probability
        if not failed and arm in ("A2", "A3"):
            result = old_repair.repair(buildings=env.building_mask, belief=belief, starts=starts,
                                       goals=goals, candidate_paths=paths, horizon=horizon,
                                       planner=local, initial_rollout=audited_rollout)
            paths, audited_rollout = result.paths, result.rollout_after
            accepted.extend(result.repaired_components)
            repair_attempts = result.planning_attempts
            reasons.update(result.rejection_reasons)
        if not failed and arm in ("A4", "A5"):
            result = repair_first_prefix(predictor, belief, paths, starts, goals, local, model)
            paths = result.paths
            accepted.extend(result.accepted)
            reasons.update(result.reasons)
            repair_attempts = result.attempted_components

        if accepted:
            changed = {i for component in accepted for i in component}
            assert all(paths[i] == old_paths[i] for i in range(fleet) if i not in changed)
            assert validate_joint_paths(env.building_mask, paths, starts)
        analyze = min(horizon, 4 if arm in ("A3", "A4", "A5") else horizon)
        holds = predictor._prepare_holds(paths, analyze, None, None)
        repaired_first = model.evaluate(tuple(path[1] for path in paths), holds[0])[0] if model else None
        if not failed and arm in ("A3", "A5") and not nominal.last_plan_fallback:
            refs = tuple(path[1] for path in paths)
            recover = [i for i in env.assignments if all(p == paths[i][0] for p in paths[i])]
            first_holds, _, _ = choose_first_holds(model, refs, holds[0], BUDGET, recover)
            holds = (first_holds, *holds[1:])
        if arm == "A0" or failed:
            selected = min(2, horizon)
            risks = {1: 0.} if failed else None
        elif audited_rollout is not None and arm in ("A1", "A2"):
            decision = selector.choose(audited_rollout)
            selected = decision.selected_horizon
            risks = {h: audited_rollout.at(h).fleet_conflict_probability for h in range(1, horizon + 1)}
        else:
            risks = forecast(predictor, belief, paths, model if arm != "A4" else None, holds, analyze)
            candidates = [h for h in (1, 2, 4) if h in risks]
            selected = max((h for h in candidates if risks[h] <= BUDGET), default=1)
        planning_ms = (perf_counter() - started) * 1000
        planning_cpu_ms = (process_time() - cpu_started) * 1000
        if risks is None:
            # Baseline forecasts are observational and outside the timed control path.
            risks = forecast(predictor, belief, paths, None, holds[:selected], selected)
        if raw_risk is None:
            raw_risk = risks[1]
        issued = min(selected, steps - now)
        error = float(np.linalg.norm(np.asarray(starts) - np.asarray(env.positions), axis=1).mean())
        for i, path in enumerate(paths):
            ledger_paths[i][plan_id] = path
        reached = [0] * fleet
        actual = []
        kinds = Counter()
        for j in range(1, issued + 1):
            refs = [path[j] for path in paths]
            step_holds = holds[j - 1]
            for i in range(fleet):
                ledgers[i].append(IssuedPathAction(env.step_id + 1, plan_id, j, step_holds[i]))
            env._execute_controlled_step(refs, .25, hold_mask=list(step_holds))
            physical.execute(env.positions, step_holds)
            actual.append(bool(env.last_pre_filter))
            if j == 1:
                kinds.update({event.kind for event in env.last_pre_filter})
            for i in range(fleet):
                if not step_holds[i] and env.positions[i] == refs[i]:
                    reached[i] = j
            attained = env._state_messages(env.step_id, j, plan_id, reached)
            channel.send(attained)
            channel.deliver(env.step_id)
        for i, message in enumerate(messages):
            ledgers[i] = [action for action in ledgers[i] if action.timestamp > message.timestamp]
            needed = {action.path_id for action in ledgers[i]} | {message.path_id, plan_id}
            ledger_paths[i] = {k: v for k, v in ledger_paths[i].items() if k in needed}
        observed = {h: int(any(actual[:h])) for h in range(1, issued + 1)}
        cycles.append({
            "step": now, "selected": selected, "issued": issued, "raw_first_risk": raw_risk,
            "repaired_first_risk": repaired_first, "risk": risks, "outcome": observed,
            "over_budget": risks[selected] > BUDGET,
            "planning_cpu_ms": planning_cpu_ms,
            "first_kinds": dict(kinds), "planning_ms": planning_ms, "start_error": error,
            "repair_attempts": repair_attempts, "repairs_accepted": len(accepted),
            "repair_reasons": dict(reasons), "reconstruction_fallback": history["conditioning_fallback_count"],
            "nominal_fallback": failed or nominal.last_plan_fallback,
            "extra_holds": sum(new and not base for new, base in zip(holds[0], prior_holds[0])),
            "first_pre_filter_conflict": observed[1],
            "all_first_holds": all(holds[0]),
        })
    summary = env.summary()
    responses = [t.completion_step - t.release_step for t in env.target_pool.completed]
    return {
        "arm": arm, "seed": seed, "fleet": fleet, "delay": delay, "steps": steps,
        "samples": samples, "tape_sha256": env.tape["metadata"]["payload_sha256"],
        "throughput": summary["throughput"], "responses": responses,
        "unfinished_ages": [steps - t.release_step for t in env.target_pool.active.values()],
        "p90_response_time": float(np.percentile(responses, 90)) if responses else None,
        "safety_interventions": summary["safety_intervention_count"],
        "grid_collisions": summary["collision_count"],
        "physical_pair_contacts": physical.events["physical_pair_contacts"],
        "physical_pair_near_misses": physical.events["physical_pair_near_misses"],
        "physical_building_contacts": physical.events["physical_building_contacts"],
        "open_contact_free_close_approaches": int((physical.active_close & ~physical.close_had_collision).sum()),
        "cycles": cycles,
    }


def run_condition(spec):
    seed, fleet, delay, steps, samples, output, arms = spec
    output = Path(output)
    tape_path = output / "tapes" / f"n{fleet}_s{seed}.json"
    for arm in arms:
        path = output / "episodes" / f"n{fleet}_d{delay}_s{seed}_{arm}.json"
        if path.exists():
            continue
        data = run_episode(seed, fleet, delay, arm, steps, tape_path, samples)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        temp.replace(path)
    return seed, fleet, delay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--seeds", type=int, nargs="+", default=FORMAL_SEEDS)
    parser.add_argument("--fleets", type=int, nargs="+", default=FLEETS)
    parser.add_argument("--delays", type=int, nargs="+", default=DELAYS)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=tuple(ARMS))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    manifest = {
        "seeds": list(args.seeds), "fleets": list(args.fleets), "delays": list(args.delays),
        "steps": args.steps, "samples": args.samples, "arms": list(args.arms), "budget": BUDGET,
        "arm_definitions": {arm: ARMS[arm] for arm in args.arms},
        "python": platform.python_version(), "numpy": np.__version__,
        "source_sha256": {
            str(path.relative_to(Path(__file__).resolve().parents[1])).replace(chr(92), "/"):
            sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__).resolve(),
                         *sorted((Path(__file__).resolve().parents[1] / "src/bpc_rhcr").rglob("*.py"))]
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        parser.error("saved protocol differs from the requested experiment")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "episodes").mkdir(exist_ok=True)
    for fleet in args.fleets:
        for seed in args.seeds:
            tape = args.output / "tapes" / f"n{fleet}_s{seed}.json"
            if tape.exists():
                metadata = load_tape(tape)[0]["metadata"]
                if (metadata["seed"], metadata["uav_count"], metadata["episode_steps"]) != (seed, fleet, args.steps):
                    raise ValueError("saved tape does not match protocol")
            else:
                write_tape(tape, build_tape(seed, config_for(seed, fleet, args.steps)))
    # Trigger JIT initialization outside episode timings and before workers start.
    from bpc_rhcr import ComponentFactor, JointBelief
    grid = np.zeros((2, 2), dtype=bool)
    CompiledJointBeliefPredictor(grid, samples=1).predict(
        JointBelief(1, (ComponentFactor.from_mapping((0,), {((0, 0),): 1.}),)),
        (((0, 0), (1, 0)),),
    )
    cases = [(seed, fleet, delay, args.steps, args.samples, args.output, args.arms)
             for seed in args.seeds for fleet in args.fleets for delay in args.delays]
    if args.workers == 1:
        for i, result in enumerate(map(run_condition, cases), 1):
            print(i, len(cases), result, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, result in enumerate(pool.map(run_condition, cases), 1):
                print(i, len(cases), result, flush=True)


if __name__ == "__main__":
    main()
