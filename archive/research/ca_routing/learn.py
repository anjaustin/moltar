"""Disjunction learning using only switching rectangles and clocked bit copies.

Coordinates are local to each rectangle, southwest first. Indices pack the
rectangles into a word for the GPU. Nothing here takes a target function.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

from fabric import Grid


class Wire(NamedTuple):
    tick: int
    site: int
    later: int
    dest: int


@dataclass(frozen=True)
class Program:
    boards: tuple
    base: tuple
    links: tuple

    def starts(self):
        offset = 0
        for g in self.boards:
            yield offset, g
            offset += g.size

    def check(self):
        ports = 0
        for offset, g in self.starts():
            for i in g.ports:
                ports |= 1 << (offset+i)
        used = list(self.base)
        if any(u & ~ports for u in used):
            raise ValueError("bad base launch")
        n = sum(g.size for g in self.boards)
        for t, i, u, j in self.links:
            if not (0 <= t < u < len(used) and 0 <= i < n and 0 <= j < n):
                raise ValueError("bad wire")
            if not (ports >> j) & 1 or (used[u] >> j) & 1:
                raise ValueError("overlapping or non-boundary drive")
            used[u] |= 1 << j
        return self


class Step(NamedTuple):
    active: int
    bits: int
    pending: int


def simulate(program, bits=0):
    """One site at a time. Schedule a copy only after its source has acted."""
    events = list(program.base)
    links = [[] for _ in events]
    for link in program.links:
        links[link.tick].append(link)
    transit = []
    for offset, g in program.starts():
        for k in range(g.size):
            j = offset+k
            north = 1 << (j+g.width) if k+g.width < g.size else 0
            east = 1 << (j+1) if k % g.width != g.width-1 else 0
            transit.append((north, east))
    if bits < 0 or bits >> len(transit):
        raise ValueError("bad starting field")
    pending = 0
    trace = []
    for t, drive in enumerate(events):
        if pending & drive:
            raise ValueError("occupied injection")
        a = pending | drive
        pending = 0
        for i, destinations in enumerate(transit):
            if (a >> i) & 1:
                pending |= destinations[(bits >> i) & 1]
        bits ^= a
        trace.append(Step(a, bits, pending))
        for _, i, later, j in links[t]:
            events[later] |= ((a >> i) & 1) << j
    if pending:
        raise ValueError("undrained circuit")
    return trace


# Five sites per feature: vertical working switch and tap, isolated record,
# horizontal coincidence gate and tap. One 2x2 rectangle per OR node.
PAIR = (Grid(1, 2), Grid(1, 1), Grid(2, 1))
STRIDE = 5


@lru_cache(maxsize=64)
def template(n, count):
    if n < 1 or n & (n-1) or count < 1:
        raise ValueError("positive power-of-two feature count and nonempty history required")
    links = []
    for index in range(count):
        t = STRIDE*index
        layer = []
        for j in range(0, 5*n, 5):
            # An active, still-eligible feature reaches its tap one tick later.
            layer.append((t+1, j+1))
            # Two copies read the gate after the negative label strobe.
            links.extend((Wire(t+1, j+1, t+2, j+3), Wire(t+1, j+1, t+3, j+3)))
            # The first east arrival at the gate triggers both changes.
            links.extend((Wire(t+3, j+4, t+4, j), Wire(t+3, j+4, t+4, j+2)))
        root = 5*n
        while len(layer) > 1:
            upper = []
            for k in range(0, len(layer), 2):
                time, left = layer[k]
                right = layer[k+1][1]
                # A second east and a first north coincide at their common sink.
                links.extend((Wire(time, left, time+1, root+2), Wire(time, left, time+2, root+2),
                              Wire(time, right, time+2, root+1), Wire(time, right, time+3, root+1)))
                upper.append((time+3, root+3))
                root += 4
            layer = upper
    last, tap = layer[0]
    ticks = max(last+1, t+6)
    return PAIR*n+(Grid(2, 2),)*(n-1), tuple(links), ticks, last-t, tap


def learn(n, history):
    """Each row is (feature mask, label). None = prediction without training."""
    boards, links, ticks, _, _ = template(n, len(history))
    events = [0]*ticks
    for index, (x, y) in enumerate(history):
        if not 0 <= x < 1 << n or y not in (0, 1, None):
            raise ValueError("bad training data")
        t = STRIDE*index
        for i in range(n):
            bit = 1 << (5*i)
            if x & (1 << i):
                events[t] |= bit
                events[t+1] |= bit
            if y == 0:
                events[t] |= bit << 3
                events[t+4] |= bit << 3
    return Program(boards, tuple(events), links).check()


def readout(n, count, trace):
    _, _, ticks, delay, tap = template(n, count)
    if len(trace) != ticks:
        raise ValueError("wrong trace length")
    return tuple((trace[t+delay].active >> tap) & 1 for t in range(0, STRIDE*count, STRIDE))


def record(n, bits, offset=2):
    return sum(((bits >> (5*i+offset)) & 1) << i for i in range(n))


def lessons(target, query):
    """Two negative witnesses. Each sees a disjoint subset of irrelevant features."""
    return ((5 & ~target, 0), (10 & ~target, 0), (query, None))


def controller(history, links=None):
    """Compile the four pre-existing rectangles and all timed connections verbatim."""
    from reconsider import BOARDS, LINKS, boot, observe

    offsets = [0, 2, 4, 6]
    frames = [boot(*history[0])]
    frames.extend(observe(*ab, LINKS if links is None else links) for ab in history[1:])
    events, copies = [], []
    for f in frames:
        start = len(events)
        events.extend(sum(mask << shift for mask, shift in zip(row, offsets)) for row in f.base)
        copies.extend(Wire(start+t, offsets[j]+i, start+u, offsets[k]+l)
                      for slot in f.links for t, j, i, u, k, l in slot)
    return Program(BOARDS, tuple(events), tuple(copies)).check()
