"""Replay the conditional decrement. Run with python3 -B -S memory_check.py."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys


def vertical(j):
    return 4 + j if j <= 2 else 5 + j  # j >= 1 only


def schedule(n, a, b, c):
    """Prepare both representations before choosing a selector or register."""
    w = n + 3
    events = [(0 if a else 4, 1, 0), (1 if b else 5, 0, 1),
              (2, 0, 0), (6, 0, 0), (7, 2, 0), (9, 0, 2), (4+c, 3, 0)]
    events.extend((2*x+4, x, 0) for x in range(4, w))
    inputs = [0] * (2*w+6)
    for t, mask in enumerate(gate(a, b).inputs):
        inputs[t] = sum(1 << (i % 3 + w*(i//3)) for i in range(9) if mask >> i & 1)
    inputs[4+c] |= 1 << 3
    for x in range(4, w):
        inputs[2*x+4] |= 1 << x
    assert len(events) == n+6
    assert sorted(events) == [(t, x, y) for t, mask in enumerate(inputs)
                              for x in range(w) for y in range(3) if mask >> (x+w*y) & 1]
    k = 2*w+2
    taps = [(6, k)]
    if n >= 2:
        taps.append((7+c, k+2))
    taps.extend((6+j+vertical(j), k+2+j) for j in range(1, n-1))
    return events, Frame(Grid(w, 3), tuple(inputs), tuple(taps))


def arrivals(n, m, u, events):
    """Absolute times in row order; no tick loop, comparisons of labels or arithmetic oracle."""
    w = n + 3
    pending, merges = defaultdict(list), defaultdict(int)
    for t, x, y in events:
        pending[x, y].append(t)
    initial = {(0, 0): u, (2, 2): 1}
    initial.update({(3+j, 2): m >> j & 1 for j in range(n)})
    state, visits, edges = 0, [], {}
    for y in range(3):
        for x in range(w):
            raw = pending.pop((x, y), [])
            times = sorted(set(raw))
            visits.append(times)
            bit = initial.get((x, y), 0)
            for t in times:
                if raw.count(t) > 1:
                    assert raw.count(t) == 2 and (t, x, y) not in events
                    merges[t] |= 1 << (x+w*y)
                assert (x, y, bit) not in edges  # at most once on each directed edge
                edges[x, y, bit] = t-x-y
                pending[x+bit, y+1-bit].append(t+1)
                bit ^= 1
            state |= bit << (x+w*y)
    assert all(x == w or y == 3 for x, y in pending)
    return state, tuple(sorted(merges.items())), visits, edges


def samples(n, f, old, new):
    answer = f | (((old & 1) << 1) if n > 1 else 0)
    return answer | sum((1 - (new >> j & 1)) << (j+1) for j in range(1, n-1))


def follow(first, second):
    """One uninterrupted run; observe only the second frame."""
    return Frame(first.grid, first.inputs + second.inputs,
                 tuple((t+len(first.inputs), i) for t, i in second.probes))


def replay(n, a, b, c, counts):
    events, frame = schedule(n, a, b, c)
    grid, duration = frame.grid, len(frame.inputs)
    w, k = grid.width, 2*grid.width+2
    blind = Frame(grid, frame.inputs, ())
    repeat = follow(frame, frame)
    read = follow(frame, schedule(n, 0, 0, 1)[1])
    # Frame accepts one tap per tick. Sweep one site per rerun.
    scans = [Frame(grid, frame.inputs, tuple((t, i) for t in range(duration)))
             for i in range(grid.size)]
    for m, u in product(range(1 << n), (0, 1)):
        start = u | (1 << k) | (m << (k+1))
        r = frame.run(start, balanced=not c)
        state, mergers, visits, edge = arrivals(n, m, u, events)
        assert (r.state, r.mergers) == (state, mergers)
        for scan, times in zip(scans, visits):
            assert scan.run(start).answer == sum(1 << t for t in times)
        assert max(map(max, visits)) == max(11, 2*w+2) < duration
        assert r.answer == sum((t in visits[i]) << j for j, (t, i) in enumerate(frame.probes))

        alpha, beta = (-1 if a else 3), (0 if b else 4)
        F = max(2, alpha) if u else max(2, alpha, beta)
        assert tuple(edge[2, y, 1] for y in range(3)) == ((5, 6, F) if u else (6, 5, F))
        assert edge[2, 2, 0] == 7 and edge[3, 0, 0] == edge[3, 1, 0] == 1+c
        assert all(edge[3+j, 1, 0] == vertical(j) for j in range(1, n))
        f = a & (u | b)
        fire = c & f
        new = (m-fire) % (1 << n)
        assert (F == 2) == f and r.answer == samples(n, f, m, new)
        assert state == u | (1 << k) | (new << (k+1))
        assert mergers == (((7, 1 << (k+1)),) if fire else ())
        assert all(len(v) == 2 for v in visits[:k+1])
        for j in range(n):
            assert len(visits[k+1+j]) == 2 - (fire and m % (1 << j) == 0)
        wrap = (w-1, 2, 1) not in edge
        assert wrap == (fire and m == 0)
        assert sum(x+d == w or y+1-d == 3 for x, y, d in edge) == n+6-fire

        silent = blind.run(start)
        assert (silent.state, silent.mergers) == (state, mergers)
        diverted = start ^ (1 << k)  # same inputs and gate visits; route first event north
        control = frame.run(diverted, balanced=True)
        assert (control.answer & 1, control.state, control.mergers) == (f, diverted, ())
        if mergers:
            assert grid.walk(state, k+1)[0] == start  # isolated post-drain repair
        twice = repeat.run(start)
        last = (m-2*fire) % (1 << n)
        assert twice.state == u | (1 << k) | (last << (k+1))
        assert twice.mergers == mergers + tuple((t+duration, mask) for t, mask in mergers)
        assert twice.answer == samples(n, f, new, last)
        suffix = read.run(start)
        assert (suffix.state, suffix.mergers, suffix.answer) == (state, mergers, samples(n, 0, new, new))
        if not u:
            and_word = state >> (k+1)
        else:
            differs = and_word != state >> (k+1)
            assert differs == ((a, b, c) == (1, 0, 1))
            counts["selector contrasts"] += differs
        counts["cases"] += 1
        counts["writes"] += len(mergers)
        counts["wraps"] += wrap
        counts["c=0"] += 1-c


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O: this replay requires assertions.")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "ca_routing"))
    from fabric import Frame, Grid, gate

    totals = Counter()
    for width in range(1, 9):
        for abc in product((0, 1), repeat=3):
            replay(width, *abc, totals)
    assert totals == {"cases": 8160, "writes": 1530, "wraps": 24,
                      "c=0": 4080, "selector contrasts": 510}
    print("PASS:", dict(totals))
    print("All cases: arrival times + fabric, no probes, corner flip, repeat, common 00.")
    print("Isolated post-drain repairs:", totals["writes"])
