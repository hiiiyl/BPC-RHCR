"""Bounded causal interaction history and joint right-of-way proposals."""
from collections import deque
from dataclasses import dataclass
from .motion import TRACKING_MOVES, detect_conflict_events, diagonals_cross, legal_transition
from .service_prefix_evaluator import _service_distances


@dataclass(frozen=True)
class Receipt:
    step: int
    positions: tuple
    references: tuple
    holds: tuple
    interventions: tuple
    edges: tuple
    distances: tuple
    tasks: tuple


def build_receipt(grid, radius, step, before, after, refs, holds, interventions, edges, goals, tasks):
    """Augment observed offer conflicts with competing shortest-path successors."""
    distances, intents = [], []
    mask = grid.tobytes()
    for i, (x,y) in enumerate(after):
        if tasks[i] is None:
            distances.append(0.)
            intents.append((x,y))
            continue
        field = _service_distances(grid.shape, mask, goals[i], radius)
        distance = field[y,x]
        distances.append(float(min(distance, grid.size + 1)))
        points = [(x+dx,y+dy) for dx,dy in TRACKING_MOVES[1:]]
        descent = [p for p in points if legal_transition(grid,(x,y),p) and field[p[1],p[0]] < distance]
        intents.append(min(descent, key=lambda p: ((p[0]-goals[i][0])**2+(p[1]-goals[i][1])**2,p)) if descent else (x,y))
    evidence = set(edges)
    for event in detect_conflict_events(after, intents, step):
        if any(before[i] == after[i] and (holds[i] or interventions[i]) for i in event.agents):
            evidence.add(event.agents)
    return Receipt(step,tuple(after),tuple(refs),tuple(holds),tuple(interventions),
                   tuple(sorted(evidence)),tuple(distances),tuple(tasks))


@dataclass(frozen=True)
class Component:
    members: tuple
    edges: tuple
    cells: tuple
    tasks: tuple
    repetitions: int

    @property
    def key(self):
        return self.members, self.cells, self.tasks


def components(edges):
    graph = {}
    for a, b in edges:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    while graph:
        stack = [next(iter(graph))]
        visited = set()
        while stack:
            i = stack.pop()
            if i in visited:
                continue
            visited.add(i)
            stack.extend(graph.pop(i) - visited)
        yield tuple(sorted(visited))


class InteractionHistory:
    def __init__(self, window=6, repetitions=3, cooldown=4):
        if not 2 <= repetitions <= window or cooldown < 1:
            raise ValueError("invalid recurrence window")
        self.rows = deque(maxlen=window)
        self.repetitions = repetitions
        self.cooldown = cooldown
        self.last_attempt = {}

    def observe(self, row, *, delivered_through):
        if row.step > delivered_through or self.rows and row.step != self.rows[-1].step + 1:
            raise ValueError("receipts must be delivered and contiguous")
        self.rows.append(row)
        self.last_attempt = {k: t for k, t in self.last_attempt.items() if row.step < t + self.cooldown}

    def active(self):
        if len(self.rows) < self.repetitions:
            return ()
        last = self.rows[-1]
        result = []
        for members in components(last.edges):
            cells = tuple(last.positions[i] for i in members)
            tasks = tuple(last.tasks[i] for i in members)
            if not any(task is not None for task in tasks):
                continue
            recent = []
            for row in reversed(self.rows):
                if any(last.tasks[i] != row.tasks[i] or last.distances[i] < row.distances[i] for i in members):
                    break
                if all(last.positions[i] == row.positions[i] for i in members) and members in components(row.edges):
                    recent.append(row)
            if len(recent) < self.repetitions:
                continue
            edges = tuple(sorted({e for row in recent for e in row.edges if set(e) <= set(members)}))
            component = Component(members, edges, cells, tasks, len(recent))
            if component.key not in self.last_attempt:
                result.append(component)
        return tuple(sorted(result, key=lambda c: (-c.repetitions, c.members)))

    def attempt(self, component, step):
        self.last_attempt[component.key] = step


def joint_options(grid, starts, goals, members):
    """Enumerate local rights of way; every participant receives an explicit slot."""
    starts = tuple(map(tuple, starts))
    occupied = set(starts)
    neighbors = {}
    for i in members:
        x, y = starts[i]
        points = [(x + dx, y + dy) for dx, dy in TRACKING_MOVES[1:]]
        neighbors[i] = sorted((p for p in points if p not in occupied and legal_transition(grid, starts[i], p)),
                              key=lambda p: ((p[0]-goals[i][0])**2 + (p[1]-goals[i][1])**2, p))
    seen = set()
    for rank in range(3):
        for leader in members:
            for concurrent in (False, True):
                targets = {i: starts[i] for i in members}
                if rank >= len(neighbors[leader]):
                    continue
                targets[leader] = neighbors[leader][rank]
                if concurrent:
                    for i in members:
                        if i == leader:
                            continue
                        for point in neighbors[i]:
                            if point not in targets.values() and not any(
                                diagonals_cross(starts[i], point, starts[j], q) for j, q in targets.items()
                            ):
                                targets[i] = point
                                break
                key = tuple(targets.items())
                if key not in seen:
                    seen.add(key)
                    yield targets

