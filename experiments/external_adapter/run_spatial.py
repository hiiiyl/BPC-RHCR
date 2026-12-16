"""Run independent shortest paths and a delayed PIBT adaptation on the external tapes."""
import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
import run_external as harness
from urban_lifelong_planning.rhcr_adapted import _goal_distance_map
from urban_lifelong_planning.motion_graph import legal_transition


class SpatialPlanner:
    coordinated = False

    def __init__(self, config, goal_radius, **kwargs):
        self.config = config
        self.radius = goal_radius
        self.age = []
        self.last_plan_fallback = False
        self.neighbors = {}

    def plan(self, buildings, positions, goals):
        mask = buildings.tobytes()
        costs = [_goal_distance_map(buildings.shape, mask, g, self.radius) for g in goals]
        pos = list(positions)
        paths = [[p] for p in pos]
        if not self.age:
            self.age = [0] * len(pos)
        for _ in range(self.config.execution_horizon):
            occupied = {p:i for i,p in enumerate(pos)}
            chosen = {}
            reserved = set()
            def choose(i, parent=None):
                p = pos[i]
                if p not in self.neighbors:
                    adj = [(p[0]+dx,p[1]+dy) for dx,dy in product((-1,0,1),repeat=2)]
                    self.neighbors[p] = [q for q in adj if legal_transition(buildings,p,q)]
                def key(q):
                    return costs[i][q[1],q[0]], q != p, q
                for q in sorted(self.neighbors[p],key=key):
                    if self.coordinated:
                        if q in reserved or (parent is not None and q == pos[parent]):
                            continue
                        reserved.add(q)
                        chosen[i] = q
                        j = occupied.get(q)
                        if j is not None and j not in chosen and not choose(j,i):
                            continue
                    chosen[i] = q
                    return True
                chosen[i] = p
                reserved.add(p)
                return False
            for i in sorted(range(len(pos)),key=lambda i:(-self.age[i],i)):
                if i not in chosen:
                    choose(i)
            new = [chosen[i] for i in range(len(pos))]
            if self.coordinated:
                assert len(set(new)) == len(new)
                assert all(q == pos[i] or q not in occupied or new[occupied[q]] != pos[i] for i,q in enumerate(new))
            for i,q in enumerate(new):
                paths[i].append(q)
                self.age[i] = self.age[i]+1 if costs[i][q[1],q[0]] > 0 else 0
            pos = new
        return paths


class DelayedPIBT(SpatialPlanner):
    coordinated = True
