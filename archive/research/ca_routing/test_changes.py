"""Check two descriptions of the grid using only switch changes or ordered sets."""

import unittest
from collections import defaultdict
from dataclasses import replace
from itertools import product
from typing import NamedTuple

from fabric import Frame, Grid, gate


class Trace(NamedTuple):
    times: tuple  # One integer per site; bit t marks a change during tick t.
    final: int
    mergers: tuple


def by_changes(frame, start):
    """Keep two switch snapshots. A rise acts above; a fall acts to the right."""
    w, h = frame.grid.width, frame.grid.height
    prev = cur = [(start >> i) & 1 for i in range(w*h)]
    times = [0]*(w*h)
    mergers = []
    for t, drive in enumerate(frame.inputs + (0,)):  # Include the drain check.
        new = cur.copy()
        ties = 0
        for i in range(w*h):
            left_fell = i % w != 0 and prev[i-1] > cur[i-1]
            below_rose = i >= w and prev[i-w] < cur[i-w]
            if left_fell and below_rose:
                ties |= 1 << i
            if drive & (1 << i) and (left_fell or below_rose):
                return None  # Occupied external injection.
            if left_fell or below_rose or drive & (1 << i):
                new[i] = 1 - cur[i]
                times[i] |= 1 << t
        if ties:
            mergers.append((t, ties))
        prev, cur = cur, new
    if prev != cur:
        raise ValueError("incomplete frame")
    return Trace(tuple(times), sum(b << i for i, b in enumerate(cur)), tuple(mergers))


def offsets(grid):
    return [i % grid.width + i // grid.width for i in range(grid.size)]


def by_order(frame, start):
    """Union and alternate, one site at a time. No synchronous stepping."""
    rank = offsets(frame.grid)
    w = frame.grid.width
    times, north, east = [], [], []
    mergers = defaultdict(int)
    final = start
    for i, r in enumerate(rank):
        own = {t-r for t, mask in enumerate(frame.inputs) if mask & (1 << i)}
        left = east[i-1] if i % w else set()
        below = north[i-w] if i >= w else set()
        if own & (left | below):
            return None
        for k in left & below:
            mergers[k+r] |= 1 << i
        visits = sorted(own | left | below)
        first = (start >> i) & 1
        north.append(set(visits[first::2]))
        east.append(set(visits[1-first::2]))
        final ^= (len(visits) % 2) << i
        times.append(sum(1 << (k+r) for k in visits))
    return Trace(tuple(times), final, tuple(sorted(mergers.items())))


def compact(frame):
    """Replace t-x-y by its ordinal, moving the detector along with the inputs."""
    rank = offsets(frame.grid)
    launches = [(t-r, i) for t, mask in enumerate(frame.inputs)
                for i, r in enumerate(rank) if mask & (1 << i)]
    probes = [(t-rank[i], i) for t, i in frame.probes]
    keys = sorted({k for k, _ in launches + probes})
    order = {k: n for n, k in enumerate(keys)}
    inputs = [0]*(len(keys) + max(rank))
    for k, i in launches:
        inputs[order[k]+rank[i]] |= 1 << i
    taps = tuple((order[k]+rank[i], i) for k, i in probes)
    return Frame(frame.grid, tuple(inputs), taps), order


class ChangeTests(unittest.TestCase):
    def check(self, frame, start):
        trace = by_changes(frame, start)
        self.assertEqual(trace, by_order(frame, start))
        if trace is None:
            with self.assertRaisesRegex(ValueError, "occupied injection"):
                frame.run(start)
            return None
        # The engine permits one observation per tick. Repeat once per site.
        for i, times in enumerate(trace.times):
            taps = tuple((t, i) for t in range(len(frame.inputs)))
            out = replace(frame, probes=taps).run(start)
            self.assertEqual((out.answer, out.state, out.mergers),
                             (times, trace.final, trace.mergers))
        return trace

    def test_boundary_streams(self):
        # All subsets of sites 0,1,2 at each of four ticks, then drain.
        legal = ties = 0
        for drives in product(range(8), repeat=4):
            frame = Frame(Grid(2, 2), drives + (0, 0), ())
            for start in range(16):
                trace = self.check(frame, start)
                if trace is not None:
                    legal += 1
                    ties += bool(trace.mergers)
        self.assertEqual((legal, ties), (27648, 8048))
        print(f"2x2: {legal} legal, {65536-legal} rejected, {ties} with a merger")

    def test_all_nine_site_queries(self):
        cases = ties = changed = 0
        for slot, a, b in product((4, 5, 6), range(2), range(2)):
            frame = gate(a, b, late_b=slot)
            other, order = compact(frame)
            self.assertNotEqual([(t, m) for t, m in enumerate(frame.inputs) if m],
                                [(t, m) for t, m in enumerate(other.inputs) if m])
            fixed = replace(other, probes=frame.probes)
            for start in range(512):
                trace = self.check(frame, start)
                self.assertIsNotNone(trace)
                moved = self.check(other, start)
                self.assertIsNotNone(moved)
                for i, r in enumerate(offsets(frame.grid)):
                    expected = sum(1 << (order[t-r]+r) for t in range(len(frame.inputs))
                                   if trace.times[i] & (1 << t))
                    self.assertEqual(moved.times[i], expected)
                cases += 1
                ties += bool(trace.mergers)
                x, y = frame.run(start), other.run(start)
                self.assertEqual((x.answer, x.state), (y.answer, y.state))
                unmoved = fixed.run(start)
                self.assertEqual(unmoved.state, x.state)
                changed += x.answer != unmoved.answer
        self.assertEqual((cases, ties, changed), (6144, 408, 2704))
        print(f"3x3: {cases} retimed, {ties} with a merger, {changed} fixed-tick changes")

    def test_one_snapshot_is_ambiguous(self):
        grid = Grid(2, 1)
        idle = self.check(Frame(grid, (0, 0, 0), ()), 0)
        busy = self.check(Frame(grid, (1, 1, 0), ()), 0)
        self.assertEqual(idle, Trace((0, 0), 0, ()))
        # The left bit changes twice, the right bit only at tick 2.
        self.assertEqual(busy, Trace((0b011, 0b100), 2, ()))

    def test_delaying_one_launch(self):
        # 3 -> 4 -> 5     Start with 3 and 4 set. Read only site 5.
        #      ^
        # 0    1    2
        grid = Grid(3, 2)
        start = grid.load(0, (3, 3, 3))
        self.assertEqual(start, 24)
        for prefix, end, last in (((10, 0, 0), 34, 0), ((8, 2, 0), 50, 1)):
            cut = self.check(Frame(grid, prefix, ()), start)
            self.assertEqual((cut.times[5], cut.final), (1 << 2, end))
            full = self.check(Frame(grid, prefix + (8, 8, 0, 0), ()), start)
            self.assertEqual(full.times[5], (1 << 2) | (last << 6))


if __name__ == "__main__":
    unittest.main()
