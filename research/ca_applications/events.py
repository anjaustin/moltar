"""Offline experiments with unmodified, open north/east routing rectangles."""

import sys
from collections import Counter
from itertools import product
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ca_routing"))
from fabric import Frame, Grid
from learn import Program, simulate


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def count(x):
    return f"{x:b}".count("1")


class Readout(NamedTuple):
    events: tuple  # (zero-based output rank, arrival tick)
    state: int
    mergers: int
    ticks: int
    visits: int

    def labels(self, n):
        return tuple(t-n-1-r for r, t in self.events)


def collect(times, k, *, initial=None):
    """One optional pulse per row. The encoder knows no other row's data.

    x=0 is an east-facing launch rail. y=n is a blank observation row.
    Return only the locations and times at that row, plus diagnostics.
    """
    n = len(times)
    if not 1 <= k <= n or any(t is not None and (type(t) is not int or t < 0) for t in times):
        raise ValueError("need 1..n outputs and nonnegative launch times or None")
    g = Grid(k+1, n+1)
    last = max((t for t in times if t is not None), default=0)
    drive = [0]*(last+g.width+g.height-1)
    bits = 0
    for y, t in enumerate(times):
        site = 1 << (g.width*y)
        bits |= site
        if t is not None:
            drive[t] |= site
    if initial is not None:
        bits = initial
    program = Program((g,), tuple(drive), ()).check()
    trace = simulate(program, bits)
    check = Frame(g, program.base, ()).run(bits)
    require(trace[-1].bits == check.state, "two simulators disagree on drained state")
    hits = []
    for t, s in enumerate(trace):
        top = s.active >> (n*g.width+1)
        while top:
            bit = top & -top
            hits.append((bit.bit_length()-1, t))
            top ^= bit
    return Readout(tuple(hits), check.state, sum(count(m) for _, m in check.mergers),
                   len(drive), sum(count(s.active) for s in trace))


def sample(values, k, *, tagged):
    n = len(values)
    if any(v is not None and (type(v) is not int or v < 0) for v in values):
        raise ValueError("need nonnegative integer samples or None")
    times = tuple(None if v is None else n*v+2*y if tagged else v+y for y, v in enumerate(values))
    return collect(times, k)


def vote(bits, k):
    """A balanced frame. Read a single fixed site at a single fixed tick."""
    n = len(bits)
    if not 1 <= k <= n or any(b not in (0, 1) for b in bits):
        raise ValueError("need n votes and a threshold in 1..n")
    grid = Grid(k+1, n+1)
    inputs = [0]*(2*(n+k)+3)
    for y, on in enumerate(bits):
        inputs[0 if on else n+1] |= 1 << (grid.width*y)
    inputs[n+1] |= 1 << (grid.width*n)
    inputs[n+k+2] = (1 << grid.width)-1
    return Frame(grid, tuple(inputs), ((n+k+1, grid.size-1),))


def snapshot(frame, state):
    """Early arrivals in the *same* voting frame; one timestamp per hit."""
    n, w = frame.grid.height-1, frame.grid.width
    result = frame.run(state, balanced=True)
    trace = simulate(Program((frame.grid,), frame.inputs, ()), state)
    require(trace[-1].bits == result.state, "snapshot state mismatch")
    ports = []
    for t, s in enumerate(trace):
        for x in range(w):
            if t <= x+n and (s.active >> (n*w+x)) & 1:
                require(x == len(ports), "nonconsecutive rank")
                ports.append(n+x-t)
    return tuple(ports), result


def verify():
    totals = Counter()
    for values in product((None, 0, 1, 2, 3), repeat=5):
        items = [(v, y) for y, v in enumerate(values) if v is not None]
        distinct = sorted({v for v, _ in items})
        for k in (1, 3, 5):
            for tagged in (False, True):
                r = sample(values, k, tagged=tagged)
                expected = sorted(5*v+y for v, y in items) if tagged else distinct
                require(r.events == tuple((j, v+6+j) for j, v in enumerate(expected[:k])),
                        "rank, timestamp or overflow error")
                if tagged or k == 5:
                    require(r.mergers == len(items)-len(expected), "wrong merger count")
                totals["tagged" if tagged else "distinct"] += 1
                if k == 5 and not tagged:
                    totals["duplicates_removed"] += r.mergers
                    if len(items) == 5:
                        naive = r.labels(5)
                        if len(naive) < 3:
                            totals["missing_median"] += 1
                        elif naive[2] != sorted(v for v, _ in items)[2]:
                            totals["wrong_median"] += 1
                        else:
                            totals["correct_median"] += 1

    state = 0
    for mask in range(1 << 12):
        times = tuple(0 if mask & (1 << y) else None for y in range(12))
        r = collect(times, 12)
        expected = tuple(y for y in reversed(range(12)) if mask & (1 << y))
        require(r.mergers == 0 and tuple(-v for v in r.labels(12)) == expected
                and tuple(j for j, _ in r.events) == tuple(range(len(expected))), "bad snapshot")
        # Eleven-vote threshold leaves twelve columns, enough for every address.
        ports, result = snapshot(vote(tuple(t is not None for t in times), 11), state)
        require(ports == expected and result.answer == (len(expected) >= 11), "reusable snapshot")
        state = result.state
        totals["masks"] += 1
        totals["addresses"] += len(r.events)

    for n in range(1, 11):
        for bits in product((0, 1), repeat=n):
            for k in range(1, n+1):
                frame = vote(bits, k)
                require(frame.query(0) == (sum(bits) >= k), "threshold or restoration failed")
                totals["thresholds"] += 1
                if n in (3, 5, 7) and k == n//2+1:
                    totals[f"frozen_wrong_{n}"] += frame.run(0, freeze=True).answer != (sum(bits) >= k)

    # The same state is reused without clearing. Each balanced query checks all visits.
    state = 0
    for a, b in product(range(8), repeat=2):
        for mask in (a, b):
            frame = vote(tuple((mask >> i) & 1 for i in range(3)), 2)
            result = frame.run(state, balanced=True)
            require(result.answer == (count(mask) >= 2), "stale vote")
            state = result.state
        totals["vote_pairs"] += 1
    require(not state, "nonzero voter after stream")

    first = collect((0, None), 2)
    again = collect((0, None), 2, initial=first.state)
    require(first.events != again.events, "expected destructive readout")
    require(collect((None, 1), 2).events == collect((0, None), 2).events, "clock alias")
    print("snapshot twice:", first.events, again.events)
    print("sample (7,2,7,4,2):")
    for tagged in (False, True):
        r = sample((7, 2, 7, 4, 2), 5, tagged=tagged)
        print("tagged" if tagged else "distinct", r.events, r.labels(5), r.mergers, r.ticks)
    for n in (1, 8, 80):
        r = collect((0,)*n, n)
        require(r.labels(n) == tuple(range(1-n, 1)) and not r.mergers, "scaled snapshot")
        print("all on: n, sites, last arrival, scheduled ticks, visits:",
              n, (n+1)**2, r.events[-1][1], r.ticks, r.visits)
    print(dict(totals))


if __name__ == "__main__":
    verify()
