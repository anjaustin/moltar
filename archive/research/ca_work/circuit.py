"""Shared observation conventions, board geometry and fixed input schedules."""

import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ca_applications"))
import activity
import fixture
from events import Grid, Program, count, require
from identify import LEAF, reduction
from learn import Step, Wire, record, simulate

__all__ = ["Grid", "Program", "Wire", "count", "record", "require", "simulate"]


@lru_cache(maxsize=32)
def shifts(boards):
    """Group north and east neighbors by displacement, including the voters."""
    routes = defaultdict(int)
    for base, g in Program(boards, (), ()).starts():
        for j in range(g.size):
            if j % g.width != g.width-1:
                routes[True, 1] |= 1 << (base+j)
            if j+g.width < g.size:
                routes[False, g.width] |= 1 << (base+j)
    return [(east, delta, mask) for (east, delta), mask in routes.items()]


class Engine:
    """Synchronous bit planes. The independent reference visits sites one by one."""

    def __init__(self, program):
        self.program = program.check()
        self.routes = shifts(program.boards)
        self.links = [[] for _ in program.base]
        for t, i, u, j in program.links:
            self.links[t].append((1 << i, u, 1 << j))

    def run(self, bits=0, inputs=None):
        events = list(self.program.base if inputs is None else inputs)
        require(len(events) == len(self.links), "bad input duration")
        pending = 0
        trace = []
        for t, drive in enumerate(events):
            require(not (pending & drive), "occupied injection")
            a = pending | drive
            pending = 0
            for east, delta, mask in self.routes:
                pending |= (a & (bits if east else ~bits) & mask) << delta
            for src, later, dest in self.links[t]:
                if src & a:
                    events[later] |= dest
            bits ^= a
            trace.append(Step(a, bits, pending))
        require(not pending, "undrained")
        return trace


def word(x, reverse):
    """Fixed reversal of pin indices, applied equally to lessons and questions."""
    if not reverse:
        return x
    return sum(((x >> j) & 1) << p for j, p in enumerate((0, 4, 2, 6, 1, 5, 3, 7)))


@lru_cache(maxsize=8)
def lesson(drive, bit):
    return fixture.fixture(((bit,)*3,), drives=(drive,))[0]


def launch(x, n=8):
    return sum(2 << (5*j) for j in range(n) if (x >> j) & 1)


@lru_cache(maxsize=16)
def reader(n):
    require(n >= 2 and n & (n-1) == 0, "need a complete binary tree")
    boards = LEAF*n+(Grid(2, 2),)*(n-1)
    links = []
    t, tap = reduction(n, 1, links)
    return Program(boards, (0,)*(t+1), tuple(links)).check(), tap


@lru_cache(maxsize=2)
def sweep(reverse):
    p, taps = activity.direct()
    slot, tap = reader(8)
    require(p.boards[:len(slot.boards)] == slot.boards and taps[0] == (10, tap), "wrong reader")
    inputs = []
    for x in range(256):
        for v in (x, 255 ^ x):
            drive = launch(word(v, reverse))
            inputs.extend((drive, drive, *slot.base[2:]))
    require(reverse or tuple(inputs) == p.base, "different direct reader")
    return Program(p.boards, tuple(inputs), p.links).check(), taps


def outputs(trace, taps):
    rails = [(trace[t].active >> j) & 1 for t, j in taps]
    return bytes(2*a+b for a, b in zip(rails[::2], rails[1::2]))


def oracle(live, x):
    return 2*bool(live & x)+bool(live & ~x)


def audit(trace, initial=0, banks=(0,)):
    """Compare every post-tick field to its predecessor; count protected bit-ticks."""
    r = sum(1 << (base+5*j) for base in banks for j in range(8))
    old = initial
    visits = frozen = touched = 0
    for s in trace:
        require(s.bits ^ old == s.active and not (old & s.active & r), "XOR or reactivation")
        visits += count(s.active)
        touched |= s.active
        frozen += count(old & r)
        old = s.bits
    require(record(8, old, 0) == record(8, old, 1), "record/working divergence")
    return visits, frozen, touched
