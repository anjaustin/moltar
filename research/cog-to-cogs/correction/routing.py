"""Calibration and routing from observable responses only. No simulator import."""
from collections import deque
from functools import lru_cache
from itertools import permutations
from typing import NamedTuple

WIRES = tuple(permutations(range(3)))  # command -> physical port
UNKNOWN = tuple(range(len(WIRES)))
PERIODS = (32, 16, 8)


class Graph(NamedTuple):
    output: tuple  # Four observed bits, packed as an integer.
    move: tuple    # For each state the three successors, in port order.


def calibrate(read, pulse):
    """Measure a commuting system by counts. The only return value used is read()."""
    a, b, c = PERIODS
    values, edges = [], []
    for k in range(c):
        for j in range(b):
            for i in range(a):
                n = len(values)
                values.append(read())
                edges.append(tuple(n + stride * (1 if x+1 < length else 1-length)
                                   for x, length, stride in zip((i, j, k), PERIODS, (1, a, a*b))))
                pulse(0)
            pulse(1)
        pulse(2)
    return Graph(tuple(values), tuple(edges))


def minimize(graph):
    """First group by current response, then by responses to progressively longer words."""
    groups = graph.output
    sizes = [len(set(groups))]
    while True:
        ids, representatives, refined = {}, [], []
        for before, row in zip(groups, graph.move):
            key = (before, *(groups[t] for t in row))
            if key not in ids:
                ids[key] = len(ids)
                representatives.append(len(refined))
            refined.append(ids[key])
        groups = tuple(refined)
        if len(ids) == sizes[-1]:
            break
        sizes.append(len(ids))
    learned = Graph(tuple(graph.output[s] for s in representatives),
                    tuple(tuple(groups[t] for t in graph.move[s]) for s in representatives))
    for s, row in enumerate(graph.move):
        assert learned.output[groups[s]] == graph.output[s]
        assert learned.move[groups[s]] == tuple(groups[t] for t in row)
    return learned, groups, sizes


def distances(graph, allow=None):
    """Minimum changes to each target. Optionally restrict transitions by error sets."""
    incoming = [[] for _ in graph.output]
    for s, row in enumerate(graph.move):
        for t in row:
            incoming[t].append(s)
    result = []
    for goal in range(16):
        work = deque(s for s, y in enumerate(graph.output) if y == goal)
        d = [-1]*len(graph.output)
        for s in work:
            d[s] = 0
        while work:
            t = work.popleft()
            for s in incoming[t]:
                if d[s] >= 0:
                    continue
                if allow is None or allow(graph.output[s] ^ goal, graph.output[t] ^ goal):
                    d[s] = d[t]+1
                    work.append(s)
        result.append(tuple(d))
    return tuple(result)


class Router:
    """A supplied policy. Every candidate is (possible wiring, possible learned state)."""
    def __init__(self, model):
        self.model = model
        self.cost = distances(model)
        assert all(min(row) == 0 for row in self.cost)
        self.by_rule = tuple(tuple(i for i, r in enumerate(model.output) if r == y)
                             for y in range(16))
        # Bounded caches only memoize pure decisions. Eviction cannot change an answer.
        self.start = lru_cache(1024)(self._start)
        self.decide = lru_cache(32768)(self._decide)

    def _start(self, current, wirings):
        return tuple((w, s) for w in wirings for s in self.by_rule[current])

    def _decide(self, candidates, goal):
        """Choose a command before seeing its effect. Predict each possible observation."""
        d = self.cost[goal]
        best = None
        for cmd in range(3):
            after = [(w, self.model.move[s][WIRES[w][cmd]]) for w, s in candidates]
            lengths = [d[t] for w, t in after]
            rank = min(lengths), sum(lengths), cmd
            if best is None or rank < best:
                best, chosen = rank, after
        assert best[0] + 1 == min(d[s] for w, s in candidates)
        branches = {}
        for w, s in chosen:
            branches.setdefault(self.model.output[s], []).append((w, s))
        return best[2], {y: tuple(cases) for y, cases in branches.items()}
