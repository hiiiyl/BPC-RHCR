"""Confidence-screened service prefixes and component-level escape dispatch."""
from dataclasses import asdict, dataclass, replace

import numpy as np

from .confidence_risk import bound_frequency, stream_seed
from .continuous_risk import ContinuousRiskPredictor, reconstruct_dynamics
from .motion import TRACKING_MOVES, legal_transition
from .recurrence import joint_options
from .service_prefix_controller import ServicePrefixConfig, ServicePrefixController, ServicePrefixDecision
from .service_prefix_evaluator import ServicePrefixEvaluator


@dataclass(frozen=True)
class UpgradeConfig(ServicePrefixConfig):
    dynamics_samples: int = 128
    audit_samples: int = 256
    reuse_components: bool = False
    late_recovery: bool = True
    min_residual_gain: float = .125
    race_candidates: int = 18
    use_physical_risk: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.audit_samples < 1 or self.race_candidates < 1 or self.verify_samples:
            raise ValueError("upgrade requires a separate positive audit and search budget")


def _paired_structure(score, component):
    """Expected number of original pair/corridor occupancies still present."""
    cells = dict(zip(component.members, component.cells))
    state = score.terminal_positions
    counts = np.zeros(len(state))
    for a,b in component.edges:
        forward = (state[:,a] == cells[a]).all(1) & (state[:,b] == cells[b]).all(1)
        swapped = (state[:,a] == cells[b]).all(1) & (state[:,b] == cells[a]).all(1)
        counts += forward | swapped
    return float(counts.mean())


def reserve_masks(holds, interventions, physical_risks):
    implicated = tuple(bool(h or blocked > 0 or risk > 0)
                       for h,blocked,risk in zip(holds,interventions,physical_risks))
    return tuple(dict.fromkeys((tuple(holds), implicated, (True,)*len(holds))))


class UpgradedController(ServicePrefixController):
    def _model_pair(self, args, n_grid, n_motion, stage):
        cfg = self.config
        def seed(offset):
            return stream_seed(cfg.seed, args['now'], stage * 3 + offset)
        service = ServicePrefixEvaluator(self.buildings, args['belief'], args['goals'], args['assigned'],
                                         goal_radius=self.goal_radius, samples=n_grid, seed=seed(0),
                                         deviation_probability=cfg.deviation_probability)
        dynamics = reconstruct_dynamics(self.buildings, args['telemetry'], args['commands'], args['now'],
                                        samples=n_motion, deviation_probability=cfg.deviation_probability,
                                        seed=seed(1), config=cfg.dynamics)
        physical = ContinuousRiskPredictor(self.buildings,dynamics,args['goals'],seed=seed(2),
                                           deviation_probability=cfg.deviation_probability,config=cfg.dynamics)
        return service, physical

    def _models(self, belief, goals, assigned, telemetry, commands, now, horizon):
        self.search = self._model_pair(dict(belief=belief,goals=goals,assigned=assigned,telemetry=telemetry,
                                            commands=commands,now=now),
                                      self.config.samples, self.config.dynamics_samples, 0)
        return self.search

    def _feasible(self, discrete, physical, horizon):
        n = len(discrete.completed)
        return (bound_frequency(discrete.discrete_risks[horizon], n) <= self.config.discrete_budget
                and (not self.config.use_physical_risk or bound_frequency(
                    physical.at(horizon).unsafe_probability, physical.samples) <= self.config.continuous_budget))

    def _priority(self, model, score, physical, *, recovery):
        if not self.config.use_physical_risk:
            physical = replace(physical,agent_risk=(0.,)*len(physical.agent_risk))
        return super()._priority(model,score,physical,recovery=recovery)

    def _priority_key(self, discrete, physical, horizon):
        if not self.config.use_physical_risk:
            return (discrete.discrete_risks[horizon],)
        return super()._priority_key(discrete,physical,horizon)

    def _physical_nondegrading(self, new_risk, old_risk):
        return not self.config.use_physical_risk or super()._physical_nondegrading(new_risk,old_risk)

    def _evaluate(self, pair, refs, holds):
        return pair[0].evaluate(refs, holds), pair[1].evaluate_references(refs, holds)

    def _escape(self, args, component, decision):
        cfg = self.config
        paths, goals = args['paths'], args['goals']
        starts = tuple(p[0] for p in paths)
        h = args['baseline'].selected_horizon
        # Give both alternatives the same two-step observation window. Use the
        # incumbent's first command again if it requested immediate replanning.
        refs = (decision.references + decision.references[-1:])[:h]
        flags = (decision.holds + decision.holds[-1:])[:h]
        base = self.search[0].evaluate(refs, flags)
        old = _paired_structure(base, component)
        info = dict(status='unresolved', original=asdict(component), predicted_original_edges=old,
                    candidates=0, eligible=0)
        best = None
        best_rank = None
        ids = list(component.members)
        for targets in joint_options(self.buildings, starts, goals, ids):
            if info['candidates'] >= cfg.race_candidates:
                break
            info['candidates'] += 1
            rows = [list(r) for r in refs]
            holds = [list(r) for r in flags]
            previous = starts
            for tick in range(h):
                for i in ids:
                    if tick == 0:
                        p = targets[i]
                    else:
                        # Reconnect from the yielding cell toward a reachable
                        # nominal waypoint, respecting the graph's corner rule.
                        point = previous[i]
                        target = paths[i][min(tick+2,len(paths[i])-1)]
                        if target == starts[i]:
                            target = goals[i]
                        neighbors = [(point[0]+dx,point[1]+dy) for dx,dy in TRACKING_MOVES]
                        p = min((q for q in neighbors if legal_transition(self.buildings,point,q)
                                 and (q == point or q not in previous)),
                                key=lambda q: ((q[0]-target[0])**2+(q[1]-target[1])**2,q))
                    rows[tick][i] = p
                    holds[tick][i] = p == previous[i]
                previous = tuple(rows[tick])
            rows, holds = tuple(map(tuple,rows)), tuple(map(tuple,holds))
            score = self.search[0].evaluate(rows,holds)
            if bound_frequency(score.discrete_risks[h], len(score.completed)) > cfg.discrete_budget:
                continue
            remaining = _paired_structure(score,component)
            gained = base.agent_residual[ids] - score.agent_residual[ids]
            if remaining >= old or not (max(gained) >= .125 or score.service_value.mean() > base.service_value.mean()):
                continue
            motion = self.search[1].evaluate_references(rows,holds)
            if not self._feasible(score,motion,h):
                continue
            info['eligible'] += 1
            rank = (remaining, -float(score.service_value.mean()), float(score.residual.mean()),
                    float(score.interventions.mean()), info['candidates'])
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = rows, holds, score, motion, gained.tolist()
        if best is None:
            return decision, paths, info
        rows, holds, score, motion, gains = best
        edited = tuple((starts[i], *(row[i] for row in rows)) if i in ids else path for i,path in enumerate(paths))
        indices = tuple(tuple(t+1 if i in ids else (decision.indices[min(t,decision.selected_horizon-1)][i])
                              for i in range(len(paths))) for t in range(h))
        info.update(status='selected', predicted_remaining_edges=best_rank[0], paired_distance_gains=gains,
                    predicted_references=rows)
        return ServicePrefixDecision(h,indices,rows,holds,dict(score.discrete_risks),motion,True,
                                     decision.candidates_evaluated + info['candidates'],tuple(ids),
                                     dict(decision.diagnostics,mode='coordinated_escape')), edited, info

    def dispatch(self, *, component=None, **args):
        selected = super().plan(**args)
        paths = args['paths']
        race = dict(status='inactive', candidates=0)
        baseline = args['baseline']
        reserve_refs = baseline.references[:1]
        sr,pr = self._evaluate(self.search,reserve_refs,baseline.holds[:1])
        risks = pr.at(1).agent_risk if self.config.use_physical_risk else (0.,)*len(paths)
        masks = reserve_masks(baseline.holds[0],sr.agent_interventions,risks)
        reserves = []
        emergency = None
        for mask in masks:
            service,motion = self._evaluate(self.search,reserve_refs,(mask,))
            safe = self._feasible(service,motion,1)
            emergency = replace(selected,selected_horizon=1,indices=baseline.indices[:1],
                                        references=reserve_refs,holds=(mask,),feasible=safe,
                                        discrete_risks=dict(service.discrete_risks),continuous_forecast=motion,
                                        changed_agents=tuple(i for i,(a,b) in enumerate(zip(mask,baseline.holds[0])) if a!=b),
                                        diagnostics=dict(selected.diagnostics,mode='confidence_reserve'))
            if safe:
                reserves.append(emergency)
        if not selected.feasible and reserves:
            selected=reserves[0]
        if component is not None:
            selected, paths, race = self._escape(args,component,selected)
        h = selected.selected_horizon
        reserve=next((r for r in reserves if (r.references,r.holds)!=(selected.references,selected.holds)),None)
        if reserve is None and (emergency.references,emergency.holds)!=(selected.references,selected.holds):
            reserve=emergency
        def audit(stage, refs, holds):
            n = self.config.audit_samples
            pair = self._model_pair(args,n,n,stage)
            service, motion = self._evaluate(pair, refs, holds)
            length = len(refs)
            report = dict(stage=stage,samples=n,grid_upper=bound_frequency(service.discrete_risks[length],n),
                          unsafe_upper=bound_frequency(motion.at(length).unsafe_probability,n))
            row=motion.at(length)
            report['upper_bounds']=dict(grid=report['grid_upper'],unsafe=report['unsafe_upper'],
                                        contact=bound_frequency(row.contact_probability,n),
                                        near=bound_frequency(row.near_probability,n),
                                        building=bound_frequency(row.obstacle_probability,n),
                                        boundary=bound_frequency(row.boundary_probability,n))
            return service,motion,report

        service,motion,primary = audit(1,selected.references,selected.holds)
        passed = self._feasible(service,motion,h) and selected.feasible
        report = primary
        if not passed:
            if reserve is not None:
                selected=reserve
                service,motion,report = audit(2,reserve.references,reserve.holds)
                passed = reserve.feasible and self._feasible(service,motion,1)
                paths = args['paths']
                selected=replace(selected,diagnostics=dict(selected.diagnostics,mode='confidence_fallback'))
            if race['status']=='selected':
                race['status']='unresolved'
        elif race['status']=='selected':
            race['status']='issued'
        self.issued_paths=paths
        work=dict(grid_screen_samples=self.config.samples,physical_screen_samples=self.config.dynamics_samples,
                  screened_prefixes=len(self.search[0]._cache),physical_prefixes=self.search[1].evaluations,
                  audit_prefixes=report['stage'],audit_samples_per_prefix=self.config.audit_samples)
        return replace(selected,feasible=passed,discrete_risks=dict(service.discrete_risks),continuous_forecast=motion,
                       diagnostics=dict(selected.diagnostics,race=race, audit=report, primary_audit=primary,
                                        work=work,
                                        budget_status='passed' if passed else 'unresolved'))

