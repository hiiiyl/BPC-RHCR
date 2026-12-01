# BPC-RHCR algorithm specification

## 1. Joint posterior contract

Let the RCSR interaction decomposition partition the fleet into disjoint components
\(\mathcal C_1,\ldots,\mathcal C_M\). For component \(c\), retain its joint
posterior

\[
q_c(\mathbf x_c)=P(\{X_i\}_{i\in\mathcal C_c}=\mathbf x_c\mid\mathcal I_t).
\]

The complete belief is represented as the factorized joint distribution

\[
b_t(\mathbf x)=\prod_{c=1}^{M}q_c(\mathbf x_c).
\]

The factorization is exactly the disconnected-component approximation already
used by RCSR. Crucially, \(q_c\) remains a distribution over joint component
states. BPC never replaces it with \(\prod_{i\in\mathcal C_c}b_i(x_i)\).
This preserves within-component correlations caused by joint safety filtering
and task-history conditioning.

The capture mixin intercepts each component state mapping returned by the
exact or particle inference path, before the original estimator computes its
marginals. The legacy estimator return value is unchanged.

## 2. Joint Belief Predictive Rollout

For a sampled joint initial state \(\mathbf x^{(s)}_0\sim b_t\), candidate
reference path \(\pi_i\), and execution deviation probability \(p_d\), the
predictor simulates each committed step:

1. An explicit hover keeps the UAV at its current cell.
2. Otherwise, with probability \(p_d\), the UAV holds.
3. Otherwise, the deployed graph tracker projects the issued reference to the
   nearest legal one-step successor, with the same deterministic tie-breaking
   rule as RCSR.
4. The ordered joint safety filter is applied to the full fleet proposal.

Before the safety filter, record pairwise conflict attempts:
- vertex conflict: two UAVs propose the same endpoint;
- edge swap: two UAVs propose to exchange their current cells;
- occupied-vertex entry: a UAV proposes to enter another UAV's current cell;
- diagonal crossing: two diagonal segments cross at their midpoint.

The filter's intervention is recorded separately from the attempted conflict.
A filter intervention is not reported as a physical collision.

For pair \((i,j)\) and prefix length \(h\), define

\[
\hat\rho_{ij}(h)=\frac{1}{K}\sum_{s=1}^{K}
\mathbb{1}\left[\exists k\le h:\ C_{ij}^{(s)}(k)\right],
\]

where \(C_{ij}^{(s)}(k)\) is a pre-filter conflict attempt in rollout \(s\).
Fleet risk is

\[
\hat\rho_{\mathrm{fleet}}(h)=\frac{1}{K}\sum_{s=1}^{K}
\mathbb{1}\left[\exists i<j,\exists k\le h:\ C_{ij}^{(s)}(k)\right].
\]

The same sampled trajectories are evaluated at every prefix. Consequently,
the empirical cumulative risk is non-decreasing in \(h\). A pair contributes
at most one conflict count per step, even when several categories apply.
First-conflict time is the conditional mean of the first 1-based step among
trajectories with a conflict by that prefix. Fleet intervention counts
measure UAV-steps. Pair intervention counts measure pair-steps attributed to
a blocker by the ordered filter.

## 3. Risk-weighted conflict graph

At the selected analysis horizon, create one graph node per UAV. Add an edge
\((i,j)\) if either

\[
\hat\rho_{ij}\ge\tau_r
\quad\text{or}\quad
\hat\eta_{ij}\ge\tau_I,
\]

Here \(\hat\eta_{ij}\) is the probability that the ordered filter attributes a
blocked move to the pair at least once in the prefix. The edge weight is an optional impact-cost
multiplier times \(\hat\rho_{ij}+\hat\eta_{ij}\).

Connected components of this graph define candidate local-repair groups.
Isolated UAVs are not replanned by the local-repair stage.

## 4. Selective local repair

For a risk-connected component \(S\):

1. Reserve every path outside \(S\) as a fixed space-time reservation.
2. Replan UAVs in \(S\) using the original RHCR space-time solver.
3. If search fails and the solver reports blocking UAVs, expand \(S\) and retry.
4. Validate the complete fleet path family, including graph legality, vertex
   occupancy, edge swaps, diagonal crossings, and the configured following rule.
5. Re-run JBPR with the same posterior samples and random seed.
6. Accept only if the fleet risk score improves by the configured margin and
   route cost remains within the configured allowance.

The default risk score is

\[
J=\hat\rho_{\mathrm{fleet}}+
\lambda_I\frac{\mathbb E[N_{\mathrm{intervention}}]}{hN}.
\]

If no local proposal succeeds, retain the original globally planned RHCR path
family. The original RHCR planner remains the global feasibility fallback.

## 5. Risk-adaptive commitment

For candidate execution horizons \(\mathcal H\), select

\[
h^*=\max\{h\in\mathcal H:
\hat\rho_{\mathrm{fleet}}(h)\le\delta\}.
\]

If no candidate horizon satisfies the risk budget, select the shortest
executable prefix and explicitly flag the budget breach. The caller should
treat that flag as a trigger for a higher-level fallback or hold policy, not as
a guarantee of safety.

## 6. End-to-end cycle

    nominal_paths = RHCR.plan(buildings, reconstructed_starts, goals)
    prior_rollout = JBPR(joint_belief, nominal_paths)
    risk_graph = build_graph(prior_rollout)
    repaired_paths = selective_local_repair(risk_graph, nominal_paths)
    final_rollout = JBPR(joint_belief, repaired_paths)
    commitment = longest_prefix_within_risk_budget(final_rollout)
    issue(repaired_references, modeled_holds, commitment)

## 7. Assumptions and current scope

- The first version uses the same fixed execution deviation probability as the
  accepted RCSR experiment configuration. It does not claim online calibration.
- The initial implementation uses synchronized joint anchors produced by the
  current RCSR component estimator. Mixed-age joint smoothing is not included.
- Disconnected-component independence follows the existing conservative
  RCSR interaction decomposition.
- The current predictor models the discrete graph tracker and discrete joint
  safety filter. It does not prove continuous-time collision avoidance.
- Risk thresholds are empirical planning parameters. They must be calibrated on
  development seeds and evaluated on separate held-out seeds.
