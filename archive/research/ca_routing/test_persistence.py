"""Sharpness tests and counterexamples for Persistence.lean, all off device."""

import unittest
from collections import Counter
from itertools import product

from fabric import Frame, Grid
from test_changes import by_changes, by_order


def hits(times, start, length):
    return sum((times >> t) & 1 for t in range(start, start+length))


def continuous(bits, due, drive, ticks):
    """2x2, with OR even at an occupied input as in the general theorem."""
    history = [(bits, due)]
    for t in range(ticks):
        active = due | drive[t % len(drive)]
        # Scatter by coordinates, rather than using the packed edge masks.
        due = 0
        for j in range(4):
            if active & (1 << j):
                if bits & (1 << j):
                    if not j % 2:
                        due |= 1 << (j+1)
                elif j < 2:
                    due |= 1 << (j+2)
        bits ^= active
        history.append((bits, due))
    return history


class PersistenceTests(unittest.TestCase):
    def test_path_sharp(self):
        for d in range(13):
            g = Grid(d+1, 1)
            count = 1 << d
            f = Frame(g, (1,)*count+(0,)*d, ((count+d-1, d),))
            t = by_changes(f, 0)
            self.assertEqual(t, by_order(f, 0))
            self.assertEqual(t.times[-1], 1 << (count+d-1))
            self.assertEqual((t.final, f.run(0).answer), (count, 1))
        print("Straight paths d=0..12: first hit at tick 2^d+d-1 (zero based)")

    def test_windows_and_permutations(self):
        # Every three-tick drive on the three boundary sites, with two
        # extra ticks to drain. Use only legal injections for this test.
        g = Grid(2, 2)
        orders = Counter()
        legal = merged = partial = windows = forced = with_tie = 0
        for drive in product(range(8), repeat=3):
            f = Frame(g, drive+(0, 0), ())
            table = {}
            for start in range(16):
                tr = by_order(f, start)
                self.assertEqual(tr, by_changes(f, start))
                if tr is None:
                    continue
                out = f.run(start)
                self.assertEqual((out.state, out.mergers), (tr.final, tr.mergers))
                table[start] = out.state
                legal += 1
                merged += bool(tr.mergers)
                for i, j, d in ((0, 1, 1), (0, 2, 1), (0, 3, 2), (1, 3, 1), (2, 3, 1)):
                    for t in range(5-d):
                        for n in range(1, 6-t-d):
                            a = hits(tr.times[i], t, n)
                            b = hits(tr.times[j], t+d, n)
                            self.assertGreaterEqual(b, a >> d)
                            windows += 1
                            forced += a >= 1 << d
                            with_tie += bool(tr.mergers)
            self.assertEqual(len(table), len(set(table.values())))
            if len(table) < 16:
                partial += bool(table)
                continue
            images = list(range(16))
            for order in range(1, 9):
                images = [table[x] for x in images]
                if images == list(range(16)):
                    break
            self.assertEqual(images, list(range(16)))
            orders[order] += 1
        self.assertEqual((legal, merged, partial), (4608, 1024, 176))
        self.assertEqual((windows, forced, with_tie), (211968, 32960, 47104))
        self.assertEqual(orders, {1: 5, 2: 40, 4: 134, 8: 21})
        print(f"{windows} path windows, {forced} force visits; {merged}/{legal} runs with mergers")
        print(f"{partial} nonempty partial injections; total schedule orders {dict(orders)}")

    def test_continuous_period(self):
        # All 16 initial switch words, 16 pending words and 64 two-tick
        # drives. Include overlap: the algebraic theorem permits OR.
        count = transient = long_period = 0
        for start, pending, drive in product(range(16), range(16), product(range(8), repeat=2)):
            tr = continuous(start, pending, drive, 19)
            self.assertEqual(tr[3], tr[19])  # rank height 3, drive period 2
            transient += tr[2] != tr[18]
            long_period += tr[3] != tr[11]
            count += 1
        self.assertEqual((count, transient, long_period), (16384, 768, 2560))
        print(f"{count} continuous runs: {transient} need the third tick; {long_period} need period 16")

    def test_drain_matters(self):
        tr = continuous(0, 0, (1,), 8)
        self.assertEqual(tr, [(0, 0)]+[(1, 4), (4, 2), (7, 12), (10, 10)]*2)
        self.assertTrue(all(not (p & 1) for _, p in tr))
        # The decoder "some switch set" changes permanently. No individual
        # switch stays motionless once the four-state cycle starts.
        self.assertTrue(all(bits for bits, _ in tr[1:]))
        for j in range(4):
            self.assertEqual({(bits >> j) & 1 for bits, _ in tr[1:]}, {0, 1})


if __name__ == "__main__":
    unittest.main()
