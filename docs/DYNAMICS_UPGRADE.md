# Dynamics-aware BPC-RHCR

This upgrade implements a reusable controller that evaluates local path and
command repairs against multi-step task progress and continuous actuator risk.
The original `BPCController`, the A0–A5 definitions, and the archived formal
experiment remain available. The new entry point is
[`DynamicsAwareBPCController`](../src/bpc_rhcr/dynamics_controller.py).

The implementation addresses two limitations exposed by the earlier experiment:
reducing a first-step grid conflict estimate can sacrifice useful progress over
the next several steps, and a legal grid transition or explicit hold can still
produce a continuous contact while the actuator turns or brakes. This document
defines the implemented algorithm and evaluation contract. Numerical comparisons
belong in the separately frozen experiment report.

## 1. Inputs, state and information available to the controller

The controller uses two beliefs with different evidence:

| Belief | Evidence | Predicted quantities |
| --- | --- | --- |
| RCSR grid joint belief | Delayed grid messages, issued path-action history and public task history | Pre-filter grid conflict risk and executed task-goal progress |
| Position/velocity particle belief | A delayed timestamped physical snapshot and the subsequent issued reference/hold log | Continuous pair proximity, contacts, obstacle contact, boundary violations and actuator effort |

Within each RCSR component, the first belief preserves the joint state
distribution. Sampling does not replace correlated component states by
independent per-agent marginals. The continuous observer begins with the
observed joint fleet state and propagates complete fleet particles through the
same ordered discrete filter and physical actuator used for prediction.

**DA requires delayed continuous position and velocity telemetry in addition to
the original grid feedback.** Velocity is supplied by that telemetry; it is not
inferred uniquely from an instantaneous grid posterior. In the experiment the
snapshot is exact at its capture time and arrives with the same fixed delay as
the grid messages. The implementation does not add an unreported sensor-noise
or velocity-observation model.

For a planning step `now` and a telemetry capture step `anchor`, the observer
accepts precisely the contiguous issued commands with start timestamps
`anchor, ..., now - 1`. It rejects future observations, current/future commands,
missing commands, duplicate timestamps and inconsistent fleet sizes. Commands
older than the delivered snapshot can be discarded. References and explicit
hold flags are causal controller outputs; the observer receives neither the
current true physical state nor future random-tape values.

The two beliefs are **separate predictors of the same candidate commands**.
There is no claim that the physical particles have been fused into the
task-conditioned RCSR posterior. Task-endpoint evidence can therefore change
the grid belief without equivalently conditioning the physical belief. This is
an explicit approximation and a possible source of disagreement between the
two risk estimates.

## 2. Candidate paths and executable commands

RHCR supplies a complete nominal path window. A candidate consists of both:

1. the complete path family, including each initial planning position; and
2. a step-major matrix of explicit hold flags.

The candidate is evaluated as an executable command sequence, not solely as a
collection of geometric waypoints. A reference is projected to a legal one-step
tracker successor from each sampled grid state. An independently sampled
deviation can cause a stay. The audited ordered joint safety filter resolves
the resulting proposals. The accepted endpoints become the continuous
actuator's targets.

An **explicit hold** fixes the continuous target at the physical position at
the beginning of the planning step. A random stay or safety-filter stop with
`hold=False` instead tracks the accepted grid-cell centre. These are different
commands when a UAV has tracking error. Neither command resets velocity.

The search interleaves the following bounded local alternatives:

- an RHCR component replan;
- an early waypoint detour that reconnects to the original suffix;
- insertion of one or two early waits;
- removal of an existing early wait;
- one- or two-step explicit holds, hold releases and a hold for a high-risk pair.

The bounded repair set reserves up to two places for agents with immediate
predicted continuous risk, then fills the remaining places using combined
per-agent/pair risk and bounded wait debt. This prevents numerous discrete
conflicts from displacing a physical hazard from the search. Candidate ordering
retains this physical focus before using cheap nominal progress/turn scores.
Acceptance always uses the sampled, filtered execution model. The full path
window retains its length, and full-fleet graph validation checks obstacles,
vertices, swaps and diagonal crossings; `forbid_following` is inherited when
enabled by the planner. Unaffected paths and commands remain fixed for each
local proposal.

With search enabled, a first-step fleet-hold command is offered before the
geometric alternatives, so braking is explicitly evaluated under the remaining
inertia. By default the former A5 repair/dispatch output is also offered. DA
adds A5-plus-braking variants for the most exposed physical agents and their
group, and retains the original-path discrete dispatch as another candidate.
These seeds consume the evaluation budget and receive the same graph
validation, acceptance rules and objective evaluation as generated candidates.
No hold or A5 seed is automatically declared safe.

## 3. Prediction models

### 3.1 Discrete prefix risk

The discrete event is at least one pre-filter vertex conflict, edge swap,
start-occupied-cell entry or diagonal crossing by any pair during the prefix.
It differs from a continuous physical contact and from the safety filter's
intervention count.

The first-step predictor integrates independent move/stay outcomes conditional
on retained joint grid states. Small joint support is enumerated; larger
support is sampled. The audited rollout supplies the additional conditional
prefix risk. For an integrated first-step estimate `q1`, empirical first-step
risk `p1` and empirical prefix risk `ph`, the implemented adjustment is

\[
\widehat r_g(h)
=q_1+(1-q_1)\frac{\widehat p_h-\widehat p_1}{1-\widehat p_1}.
\]

If the empirical first-step risk is one, the implementation uses `q1` at one
step and the conservative value one for later prefixes. This retains the
previous A5 adjustment; it does not turn the finite-support estimate into an
exact probability under an unknown real-world process.

### 3.2 Multi-step progress and waiting

[`JointProgressEvaluator`](../src/bpc_rhcr/progress_rollout.py) samples complete
states from the task-conditioned RCSR belief. For the current task goal `g_i`,
the progress of agent `i` at horizon `h` is

\[
G_i(h)=\mathbb E[\lVert X_i(0)-g_i\rVert_2
                      -\lVert X_i(h)-g_i\rVert_2],
\qquad G(h)=\sum_iG_i(h).
\]

`X_i(h)` is the grid state after sampled deviation and the ordered execution
filter. It is not the nominal waypoint. Future task replacements are not
guessed. `W(h)` counts expected stalled agent-steps, including commanded holds,
random stays and filtered moves.

Each evaluator fixes its initial joint samples and one random stream per
trajectory. Candidate comparisons use common random numbers, and extending
the requested horizon preserves the earlier random prefix. The grid-progress
samples, discrete risk samples and physical particles remain distinct Monte
Carlo approximations.

### 3.3 Continuous rollout

The continuous state is `(p, v)`. Each planning step contains 20 control
substeps of 0.05 seconds. The default actuator is the upstream saturated PD
controller with semi-implicit Euler integration:

\[
a_t=\operatorname{clip}_{a_{\max}}
       (K_p(p^{\rm target}-p_t)-K_dv_t),\quad
v_{t+1}=\operatorname{clip}_{v_{\max}}(v_t+a_t\Delta t),\quad
p_{t+1}=p_t+v_{t+1}\Delta t.
\]

Defaults are `Kp=8`, `Kd=2.5`, `a_max=3 m/s²`, `v_max=1.8 m/s`, one-metre
cells and UAV radius `0.15 m`. A held UAV can continue moving while it brakes.
The numerical integrator is shared by the predictor and the experiment's
physical replay.

Geometry is evaluated along each complete control-substep segment:

- **Pair contact:** synchronous relative-segment separation at most `0.30 m`.
- **Close proximity:** synchronous separation below `0.60 m`, including contacts.
- **Obstacle contact:** the swept UAV disk touches an occupied cell rectangle.
  Rectangle corners use Euclidean disk distance, not a square expansion.
- **Boundary violation:** any part of the swept disk leaves the map rectangle.

The continuous budget applies to the union of close proximity, obstacle
contact and boundary violation anywhere in the fleet prefix. Thus it includes
contacts and addresses close approaches as well. Separate contact, close,
obstacle and boundary estimates remain inspectable. These prefix-union risks
are nondecreasing with horizon.

The diagnostic `near_probability` is a different quantity: a pair was close
somewhere in the predicted prefix and has not contacted anywhere in that
prefix. It can decrease as the prefix grows. It is not used for commitment or
the near-risk guard; those use the monotone `close_probability`.

All physical probabilities are finite-particle estimates. A zero estimate
means that none of the sampled trajectories triggered that event. No
confidence-bound constraint, formal collision guarantee or robustness to
unmodelled actuator error is implemented.

## 4. Objective, acceptance guards and commitment

The candidate commitment set is `{1, 2, 4}`, restricted to prefixes that fit the
available path window. A prefix is model-feasible when both

\[
\widehat r_g(h)\le\epsilon_g,
\qquad \widehat r_c(h)\le\epsilon_c
\]

hold. Both default budgets are `0.05`. Among feasible prefixes, the controller
maximizes

\[
U(h)=\frac{G(h)+\lambda_fF(h)}{h}
-\lambda_w\frac{W(h)}{Nh}
-\lambda_s\frac{S(h)}{h}
-\lambda_n\widehat r_{\rm close}(h)
+\lambda_h\frac{h-1}{h},
\]

where

\[
F(h)=\sum_i \frac{\min(d_i,10)}{10}G_i(h).
\]

`d_i` is the supplied consecutive explicit-hold debt. The experiment computes
it from known issued commands, not undisclosed current movement. This term
encourages progress for repeatedly held UAVs but is not a starvation guarantee.
For DA, `S(h)` is the average per-agent integral of squared physical acceleration
over the prefix. For A6 it is the discrete executed-displacement change cost;
the costs are therefore recorded with their ablation definitions rather than
treated as identical physical quantities.

When all feasible prefixes have nonpositive progress, the shortest feasible
prefix is selected. Otherwise utility determines commitment, with a longer
horizon breaking exact ties. This differs from always selecting the longest
budget-feasible prefix.

A local candidate always passes full-window graph validation and the selected
prefix's two risk-budget gates before it can be labelled feasible. Acceptance
then distinguishes ordinary optimization from recovery of an infeasible
decision.

### Ordinary optimization from a feasible nominal decision

The following guards use the **original nominal candidate**, rather than only
the latest accepted repair:

1. At the longest evaluated horizon, cumulative expected progress may fall by
   at most `max_progress_loss`.
2. At each configured horizon, neither risk may exceed the larger of the
   original risk and its budget. An unsafe original prefix can improve without
   being required to become feasible in one local edit.
3. Close probability at each configured horizon may rise by at most
   `max_near_increase`.
4. The joint decision key must improve; feasible alternatives dominate
   infeasible ones.

The fixed original-candidate anchor prevents a sequence of individually small
repairs from accumulating an unlimited progress loss or later-prefix risk
increase. The guards apply to configured commitment horizons, not an unbounded
future horizon.

### Recovery when no current prefix is feasible

A candidate that makes an issued prefix feasible takes priority over an
infeasible current decision **even if braking costs more than the normal
multi-step progress allowance or the unissued suffix remains risky**. Otherwise
a high-progress unsafe nominal path could exclude every useful recovery action.
The controller records the accepted exception as
`safety_recovery_progress_override` or
`safety_recovery_unissued_risk_override` when the corresponding ordinary guard
would have rejected it. Graph legality and both budgets on the selected
execution prefix are never waived.

After this recovery, further feasible alternatives within the same bounded
search retain a progress-loss limit relative to the recovered current
candidate. They rely on the selected prefix's budget gates rather than the
risk of an unissued suffix. The controller replans before executing beyond
that prefix. This recovery-specific rule does not imply that the entire
nominal planning window is physically safe, and it does not preserve the
ordinary original-anchor cumulative-progress guarantee across recovery edits.

If no evaluated candidate meets both budgets, the result explicitly reports
`feasible=False` and commits only one step. Infeasible candidates are ordered
by continuous risk, discrete risk, close risk, then utility. The controller
does not label this action safe. An explicit RHCR fallback keeps its hold
commands but still evaluates and reports inertial physical risk.

### Default configuration

The source of truth is
[`ProgressRepairConfig`](../src/bpc_rhcr/progress_repair.py) and
[`DynamicsAwareConfig`](../src/bpc_rhcr/dynamics_controller.py). The experiment
records the full configuration in its protocol manifest.

| Parameter | Default |
| --- | ---: |
| Commitment horizons | 1, 2, 4 |
| Discrete / continuous budget | 0.05 / 0.05 |
| Maximum scored candidates, including the nominal plan | 17 |
| Maximum local search rounds / affected agents | 2 / 4 |
| Maximum cumulative progress loss | 1.0 grid-distance unit |
| Maximum close-probability increase | 0.02 |
| Wait / acceleration cost weights | 0.03 / 0.002 |
| Close risk / fairness weights | 0.15 / 0.10 |
| Horizon bonus | 0.01 |
| Task-progress / physical particles | 32 / 32 |
| Discrete predictor samples in the experiment | 128 |

The candidate limit bounds full score evaluations. Candidate generation,
validation, the optional local RHCR call, and construction of the A5 seed also
consume computation and are included in end-to-end planning time. Physical
seed targeting can request an additional continuous-only forecast; the
`physical_candidate_evaluations` diagnostic records those actual predictor
evaluations separately from full candidate scores.

## 5. Integration API

The following example uses an initial snapshot, so its observation age is zero.
Subsequent cycles use the latest **delivered** snapshot and the intervening
issued-command log. The RCSR grid belief should come from the real estimator,
as described in [INTEGRATION.md](INTEGRATION.md).

```python
import numpy as np

from bpc_rhcr import ComponentFactor, JointBelief, JointBeliefPredictor
from bpc_rhcr.continuous_risk import DelayedTelemetry, IssuedCommand
from bpc_rhcr.dynamics_controller import (
    DynamicsAwareBPCController, DynamicsAwareConfig,
)

buildings = np.zeros((9, 9), dtype=bool)
starts = ((1, 1), (7, 7))
goals = ((5, 1), (7, 3))
paths = (
    ((1, 1), (2, 1), (3, 1), (4, 1), (5, 1)),
    ((7, 7), (7, 6), (7, 5), (7, 4), (7, 3)),
)
belief = JointBelief(
    2, (ComponentFactor.from_mapping((0, 1), {starts: 1.0}),),
)
telemetry = DelayedTelemetry(
    capture_step=0,
    grid_positions=starts,
    positions=np.asarray(starts, dtype=float) + 0.5,
    velocities=np.zeros((2, 2)),
)
predictor = JointBeliefPredictor(
    buildings, deviation_probability=0.25, samples=128, seed=9173,
)
controller = DynamicsAwareBPCController(predictor, DynamicsAwareConfig())
decision = controller.refine_paths(
    paths=paths, starts=starts, goals=goals, belief=belief,
    telemetry=telemetry, commands=(), now=0, assigned={0, 1},
)

references = decision.command_references()
holds = decision.issued_holds
assert len(references) == len(holds) == decision.selected_horizon
issued_log = [
    IssuedCommand(step=j, references=refs, holds=mask)
    for j, (refs, mask) in enumerate(zip(references, holds))
]
print(decision.feasible, decision.diagnostics)
```

Submit each reference row with its corresponding explicit hold row to the
executor. Append a command to the real ledger when it is actually issued; do
not insert a planned future command into the observer's history. The example
constructs the rows to show the timestamp convention. Actual transmission,
execution, observation arrival and task allocation remain the caller's
responsibility.

`plan_cycle()` additionally wraps a nominal RHCR planner and then calls the
same refinement code. `refine_paths()` is appropriate when the application
already owns nominal planning. An optional `RHCRLocalPlannerAdapter` supplies
component-replan candidates. Returned `paths`, `issued_holds` and
`command_references()` must remain paired; recomputing holds from path equality
would discard command-only repairs.

For faster execution, install the experiment dependencies and use
`CompiledJointBeliefPredictor`. Physical integration and particle grid
propagation also use optional Numba kernels when available, with the reference
implementations retained. Warm the kernels before measuring steady-state
planning CPU time.

## 6. Evaluation contract and comparison arms

[`upgrade_experiment.py`](../scripts/upgrade_experiment.py) compares these
explicit policies:

| Arm | Definition |
| --- | --- |
| `RCSR` | Complete frozen upstream Task-History configuration, goal release, `support_separated_forward_v1` reference control and fixed two-step commitment |
| `A5` | Frozen first-step risk, short-prefix repair and dispatch policy from `2177a2a4413222617b9ad205910874325b09abc9` |
| `A6` | Task-conditioned multi-step progress repair and commitment, without the physical-risk module |
| `DA` | Multi-step progress repair, causal delayed position/velocity particles and continuous-risk evaluation |

The complete RCSR configuration is taken from upstream
`experiments/main_runner.py` at
`046e98c34411e0ff864ccdfa29079e79ceafe3e8`. It is distinct from the earlier A0
nominal-reference ablation. Forward selected waypoint indices and the original
goal-release hold semantics are preserved in the issued-action ledger.

All arms use identical maps, initial states, task replacement sequences and
per-agent/per-step deviation tapes for a given seed/fleet combination. The
execution order rotates deterministically to reduce a fixed arm-order timing
bias. DA consumes additional delayed physical telemetry; A6 helps assess the
effect of enabling the physical predictor and that information together. The
comparison does not establish superiority under identical sensing information
unless a separate equal-information baseline is added.

### Hybrid task-service model

The benchmark retains the original grid environment for task assignment,
completion and grid feedback. In parallel, the physical actuator tracks each
accepted grid endpoint. DA receives delayed snapshots of that actuator, so
its future command choices can respond to estimated inertia and tracking
error. Continuous positions do **not** decide whether a task is completed, and
contact does not rewrite grid state or terminate an episode.

Accordingly, the experiment is a hybrid grid task-service benchmark with
continuous actuator evaluation. Throughput is grid-service throughput;
physical contact/proximity counts evaluate the actuator trajectories under
that contract. It is not a fully continuous navigation/task-service simulator
or evidence of flight readiness.

The new swept obstacle and boundary detectors are applied to **every arm**.
The original A5 archive used endpoint obstacle checks and did not report the
same boundary metric, so physical counts from the old and new evaluators must
not be combined as if the metric were unchanged. The frozen A5 policy can be
rerun under the shared new detector for the paired comparison.

### Event counts, calibration and timing

Pair contacts are counted on contact entry. A near miss is counted when a
close approach ends without a contact during that entire approach. Open,
contact-free approaches at episode end are recorded separately. Obstacle and
boundary events are likewise counted on entry. Event traces include the step,
substep, participating agents, physical positions/velocities, accepted grid
targets and hold commands.

These episode counts differ from the probability of any event in a forecast
prefix. Calibration should compare a forecast to the matching issued prefix
and event definition. A lower Brier score after changing the action policy can
reflect a lower event base rate; it does not by itself establish that a new
predictor is more accurate on the same commands.

The runner records whole-episode throughput, warmup-excluded throughput,
completed-task response durations, unfinished task ages, initial-cohort
completion fraction and restricted waiting, start error, grid interventions,
physical events, budget feasibility and planning CPU/wall time. RCSR's
observational risk forecast is excluded from its planning timing because it
does not choose RCSR actions. Actual physical replay is outside each arm's
planning timer; DA's physical *prediction* and causal reconstruction are
inside its planning timer.

## 7. Reproduction and provenance

Use a separate checkout of the fixed upstream revision. From the BPC repository:

```bash
git clone https://github.com/hiiiyl/RCSR-RHCR.git ../RCSR-RHCR
git -C ../RCSR-RHCR checkout --detach 046e98c34411e0ff864ccdfa29079e79ceafe3e8
python -m pip install -e '.[test,experiment]'
export RCSR_REPO_ROOT="$(pwd)/../RCSR-RHCR"
python scripts/bootstrap_upgrade.py
PYTHONPATH=src:../RCSR-RHCR/experiments/simulator/src python -m pytest -q
```

Use a fresh directory for development runs:

```bash
python scripts/upgrade_experiment.py \
  --output runs/upgrade-development \
  --seeds 9400 9401 --fleets 6 12 18 --delays 2 4 6 \
  --arms RCSR A5 A6 DA --steps 120 --workers 4 \
  --record-commands
```

The default held-out panel is 30 seeds `72000–72029`, fleets `6/12/18`, delays
`2/4/6`, four arms and 120 steps. Freeze the algorithm and configuration before
launching that panel:

```bash
python scripts/upgrade_experiment.py \
  --output runs/upgrade-heldout \
  --arms RCSR A5 A6 DA --steps 120 --workers 4
```

The commands define reproducible runs; their presence here does not assert
that a particular run has completed. Use the committed experiment report and
manifest for the actually executed dimensions and results. Development seeds
must not be relabelled as held-out after tuning.

[`config/upstream-rcsr.json`](../config/upstream-rcsr.json) pins the upstream
revision and required source blob hashes. The bootstrap checks those bytes,
which detects a modified upstream working tree even when its HEAD still has
the expected commit. Each run additionally records local source hashes,
upstream hashes, dependency versions, controller settings, seeds and tape
hashes. Resume refuses a changed protocol. It writes an episode to a temporary
file and atomically renames the completed result.

## 8. Verification coverage

The numerical and behavioural tests exercise the properties required by this
upgrade:

- between-endpoint pair contact and obstacle tunnelling;
- rounded obstacle corners and swept boundary excursions;
- residual momentum during an explicit hold;
- distinct physical targets for commanded holds and filtered/random stays;
- causal reconstruction and rejection of future or incomplete command logs;
- immutable telemetry/particle snapshots;
- stable common random prefixes and monotone union risks;
- agreement with the upstream PD/double-integrator implementation;
- Numba/reference parity for dynamics, geometry and the audited grid executor;
- full-window candidate validation, ordinary fixed progress/risk anchors,
  bounded search, physical-agent search priority and explicit infeasibility;
- a controller repair of an inertial obstacle contact while retaining
  multi-step progress;
- recovery of a model-feasible issued prefix when braking exceeds the ordinary
  progress-loss allowance, with the exception recorded in diagnostics;
- frozen A5 behaviour and complete RCSR reference/goal-release integration.

Tests establish these implementation properties for their covered cases.
General throughput, response-time and physical-safety claims require the
paired experimental results and their uncertainty estimates.
