"""Exhaustive small cases, independent synthesis and adversarial controls."""

import unittest
from collections import Counter, deque
from dataclasses import replace
from itertools import product

from fabric import ADD, TILES, Frame, Grid, compute, gate, layout, schedule


def histories(grid):
    """BFS from a blank field. Each edge represents one fully drained pulse."""
    reached = {0: ()}
    queue = deque(reached)
    ports = tuple(dict.fromkeys(grid.ports))
    while queue:
        state = queue.popleft()
        for k in ports:
            nxt, _ = grid.walk(state, k)
            if nxt not in reached:
                reached[nxt] = reached[state] + (k,)
                queue.append(nxt)
    return reached


def table(s):
    """Independent gate oracle: conditional walks, then just the probe."""
    grid = Grid(3, 3)
    result = 0
    for i in range(4):
        state = grid.load(s, [port for port, flag in ((1, i & 1), (3, i & 2)) if flag])
        _, visited = grid.walk(state, 0)
        result |= (visited >> 8) << i
    return result


def classify(s):
    """Synthesize by sorting, never calling the synchronous simulator.

    Each byte represents all input triples, index c + 2*a + 4*b. Lower
    byte: strictly before marker. Upper byte: at or before marker.
    """
    south = [0, 0xaaaa, 0]
    for y, west in enumerate((0xcccc, 0xff00, 0xf0f0, 0, 0)):
        for x, below in enumerate(south):
            if (x, y) == (2, 3):
                probe = ((west ^ (west >> 8)) | (below ^ (below >> 8))) & 255
            # Earlier at either input: union. Both early: intersection.
            first, last = west | below, west & below
            west, south[x] = (first, last) if (s >> (3*y+x)) & 1 else (last, first)
    north = [v & 255 for v in south]
    if probe == 0b10010110 and north == [0, 0, 0b11101000]:
        return ADD
    if not any(north) and (probe & 85) == ((probe >> 1) & 85):
        return sum(((probe >> (2*i)) & 1) << i for i in range(4))
    return None


def oracle(ops, a, b, carry):
    """Integer/Boolean specification. No cell or timing operations."""
    word = 0
    for i, op in enumerate(ops):
        x, y = (a >> i) & 1, (b >> i) & 1
        value = x+y+carry if op == ADD else (op >> (x+2*y)) & 1
        word |= (value & 1) << i
        carry = value >> 1
    return word | (carry << len(ops))


def behavior_counts(slots):
    """Exact Mealy machine minimization. Only the answer is observable.

    Start with the empty input. Each refinement adds one frame of possible
    future observations. Canonical numbering makes equality a fixed point.
    """
    alphabet = [gate(a, b, late_b=t) for a, b, t in product(range(2), range(2), slots)]
    edges = [[f.run(s) for f in alphabet] for s in range(512)]
    labels = [0]*512
    counts = []
    while True:
        classes = {}
        refined = []
        for row in edges:
            key = tuple((r.answer, labels[r.state]) for r in row)
            refined.append(classes.setdefault(key, len(classes)))
        if labels == refined:
            return counts
        counts.append(len(classes))
        labels = refined


class GateTests(unittest.TestCase):
    def test_distinguishable_states(self):
        self.assertEqual(behavior_counts([5]), [16])
        self.assertEqual(behavior_counts([4]), [16, 43, 44])
        self.assertEqual(behavior_counts([4, 5, 6]), [16, 62, 72])
        self.assertEqual((table(0), table(4)), (8, 8))
        write = gate(0, 0, late_b=6)
        probe = gate(1, 1)
        self.assertEqual([probe.query(write.run(s).state) for s in (0, 4)], [0, 1])

    def test_all_states_and_all_queries(self):
        grid = Grid(3, 3)
        paths = histories(grid)
        self.assertEqual((len(paths), max(map(len, paths.values()))), (512, 12))
        self.assertEqual({table(s) for s in paths if s < 256}, set(range(16)))
        self.assertEqual(max(min(len(p) for s, p in paths.items() if s < 256 and table(s) == op)
                             for op in range(16)), 7)
        for s in paths:
            outputs = sum(gate(i & 1, i >> 1).query(s) << i for i in range(4))
            self.assertEqual(outputs, table(s))

    def test_single_port_limit(self):
        grid = Grid(3, 3)
        states = [grid.load(0, [0]*k) for k in range(16)]
        self.assertEqual(grid.walk(states[-1], 0)[0], 0)
        self.assertEqual((len(set(states)), len(set(map(table, states)))), (16, 10))

    def test_order_and_state_transplant(self):
        def write(events):
            return Frame(Grid(3, 3), events + (0,)*4, ()).run(0)
        a = write((1, 1, 1, 1, 4, 1))
        b = write((1, 1, 1, 4, 1, 1))
        self.assertEqual((a.state, b.state, a.state ^ b.state), (41, 9, 32))
        self.assertEqual((a.mergers, b.mergers), (((5, 32),), ()))
        for state, op in ((a.state, 8), (b.state, 6), (a.state ^ 32, 6), (b.state ^ 32, 8)):
            self.assertEqual(sum(gate(i & 1, i >> 1).query(state) << i for i in range(4)), op)
        # Serializing the same events removes the order signal.
        grid = Grid(3, 3)
        self.assertEqual(grid.load(0, (0, 0, 0, 0, 2, 0)), grid.load(0, (0, 0, 0, 2, 0, 0)))

    def test_controlled_merger(self):
        grid = Grid(3, 3)
        targets, periods, sites = set(), Counter(), Counter()
        step = gate(0, 0, late_b=4)
        for s in range(512):
            for i in range(4):
                r = gate(i & 1, i >> 1, late_b=4).run(s)
                self.assertEqual(r.answer, (table(s) >> i) & 1)
                if i:
                    self.assertEqual((r.state, r.mergers), (s, ()))
            nxt = step.run(s)
            targets.add(nxt.state)
            if nxt.mergers:
                [(tick, mask)] = nxt.mergers
                k = mask.bit_length()-1
                self.assertEqual(mask, 1 << k)
                self.assertEqual(tick, 3+k//3+k%3)
                self.assertEqual(grid.walk(nxt.state, k)[0], s)
                self.assertEqual(step.run(nxt.state).mergers, nxt.mergers)
                sites[k] += 1
            else:
                self.assertEqual(s, nxt.state)
            v = s
            for length in range(1, 5):
                v = step.run(v).state
                if v == s:
                    periods[length] += 1
                    break
        self.assertEqual(len(targets), 512)
        self.assertEqual(periods, {1: 296, 2: 24, 4: 192})
        self.assertEqual(sites, {4: 128, 5: 32, 7: 32, 8: 24})

    def test_order_memory_from_zero(self):
        early, late = (gate(0, 0, late_b=t) for t in (4, 6))
        self.assertEqual(early.run(0).state, 48)
        self.assertEqual(late.run(0).state, 32)
        differences = Counter()
        for s in range(512):
            x = late.run(early.run(s).state).state
            y = early.run(late.run(s).state).state
            if s == 0:
                self.assertEqual((x, y, table(x), table(y)), (48, 272, 0, 4))
            differences[x != y, table(x) != table(y)] += 1
            for i in range(4):
                r = gate(i & 1, i >> 1, late_b=6).run(s)
                self.assertEqual(r.answer, (table(s) >> i) & 1)
        self.assertEqual(differences, {(False, False): 440, (True, False): 8, (True, True): 64})

    def test_all_four_mode_streams_of_length_eight(self):
        # Keep only distinct (actual state, expected phase) pairs at each
        # depth. Every outgoing edge is checked, regardless of prefix.
        frontier = {(Grid(3, 3).load(0, (0, 0, 0, 3)), 0)}
        for _ in range(8):
            following = set()
            for s, phase in frontier:
                for i in range(4):
                    r = gate(i & 1, i >> 1, late_b=4).run(s)
                    self.assertEqual(r.answer, ((8, 1, 7, 14)[phase] >> i) & 1)
                    new = (phase + (i == 0)) % 4
                    self.assertEqual(r.state, (43, 283, 139, 187)[new])
                    following.add((r.state, new))
            frontier = following
        self.assertEqual(len(frontier), 4)

    def test_freeze_omission_and_wrong_phase(self):
        frozen = Counter(sum(gate(i & 1, i >> 1).run(s, freeze=True).answer << i
                             for i in range(4)) for s in range(512))
        self.assertEqual(frozen, {0: 320, 15: 192})
        f = gate(0, 0)
        missing = replace(f, inputs=f.inputs[:9] + (0, 0, 0))
        self.assertEqual((missing.run(43).answer, missing.run(43).state), (0, 491))
        with self.assertRaisesRegex(ValueError, "unrestored"):
            missing.query(43)
        with self.assertRaisesRegex(ValueError, "merger"):
            gate(0, 0, late_b=4).query(43)
        with self.assertRaisesRegex(ValueError, "occupied"):
            Frame(Grid(3, 3), (1, 8), ()).run(0)


class SliceTests(unittest.TestCase):
    def test_exhaustive_synthesis(self):
        grid = Grid(3, 5)
        paths = histories(grid)
        self.assertEqual((len(paths), max(map(len, paths.values()))), (32768, 21))
        picks, counts = {}, Counter()
        for state in paths:
            op = classify(state)
            if op is not None:
                picks.setdefault(op, state)
                counts[op] += 1
        self.assertEqual(tuple(picks[i] for i in range(17)), TILES)
        self.assertEqual(counts[ADD], 8)
        self.assertEqual(max(len(paths[s]) for s in TILES), 9)
        # One additional pulse after AND programs XOR.
        self.assertEqual(grid.walk(TILES[8], 3)[0], 32710)
        self.assertEqual(classify(32710), 6)
        for op, s in enumerate(TILES):
            for a, b, c in product(range(2), repeat=3):
                self.assertEqual(schedule(1, a, b, c).query(s), oracle([op], a, b, c) & 1)

    def test_all_adjacent_instructions(self):
        for ops in product(range(17), repeat=2):
            for a, b, c in product(range(4), range(4), range(2)):
                self.assertEqual(compute(ops, a, b, c), oracle(ops, a, b, c))

    def test_masked_carry_alias(self):
        # Constant-zero neighbors suppress both incoming and outgoing carry.
        for a, b, c in product(range(8), range(8), range(2)):
            self.assertEqual(compute([0, ADD, 0], a, b, c), compute([0, 6, 0], a, b, c))

    def test_all_six_bit_additions(self):
        for a, b, c in product(range(64), range(64), range(2)):
            self.assertEqual(compute([ADD]*6, a, b, c), a+b+c)

    def test_ripple_and_corruption(self):
        for n in (1, 8, 16, 17, 32, 64):
            self.assertEqual(compute([ADD]*n, (1 << n)-1, 1), 1 << n)
        f = schedule(3, 3, 1)
        bits = layout((ADD, ADD, ADD))
        self.assertEqual(f.query(bits), 4)
        # Flip the switch immediately below the first inter-slice boundary.
        self.assertEqual(f.query(bits ^ (1 << 22)), 2)

    def test_constructive_reprogramming(self):
        grid = Grid(3, 2)
        for s, t in product(range(64), repeat=2):
            counts = grid.write_counts(s, t)
            serial = (k for k, n in zip(grid.ports, counts) for _ in range(n))
            self.assertEqual(grid.load(s, serial), t)
            self.assertEqual(grid.settle_counts(s, counts), t)
        grid = Grid(3, 5)
        for t in range(32768):
            counts = grid.write_counts(0, t)
            self.assertEqual(counts[:3], (0, 0, 0))
            self.assertLess(max(counts), 8)
            self.assertEqual(grid.settle_counts(0, counts), t)
        for n in (8, 17, 64):
            g = schedule(n+1, 0, 0).grid
            s, t = 0, layout((ADD,)*(n+1))
            for target in (t, layout((6,)*n + (ADD,)), 0):
                self.assertEqual(g.settle_counts(s, g.write_counts(s, target)), target)
                s = target

    def test_eight_bit_serial_boot(self):
        frame = schedule(9, 255, 1)
        grid = frame.grid
        counts = grid.write_counts(0, layout((ADD,)*9))
        self.assertEqual(sum(counts), 47916)
        state = grid.load(0, (k for k, n in zip(grid.ports, counts) for _ in range(n)))
        self.assertEqual(state, layout((ADD,)*9))
        self.assertEqual(frame.query(state), 256)


if __name__ == "__main__":
    unittest.main()
