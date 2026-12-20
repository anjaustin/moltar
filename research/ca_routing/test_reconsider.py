"""Check the clocked network against independent board and history models."""

import unittest
from collections import Counter
from itertools import product

from fabric import Frame
from reconsider import BOARDS, EMPTY, LINKS, H, Link, M, S, W, boot, observe, plan, run
from test_changes import by_changes, by_order
from test_prior import PAIRS, STATES, word

CHECK = {ab: observe(*ab) for ab in PAIRS}
START = {ab: boot(*ab) for ab in PAIRS}


def code(q, m, warning, ends=0):
    return (2*(ends & 1), (q ^ (m & 1)) | (ends & 2), warning | ((ends >> 1) & 2), word(q, m))


def visible(bits):
    return bits[S] & 1, bits[H] & 1, bits[W] & 1, bits[M]


def specification(q, m, warning, ab):
    """Use only the latest pair of readings to select the next prediction."""
    p, e = q ^ (m & 1), ab[0] & ab[1]
    prev = p ^ warning
    new = e if prev == e else p
    change = p ^ new
    signals = p, e, p ^ e, warning, change, new ^ e
    return signals, (0, new, e ^ new, word(q, (m-change) % 4))


def count(x):
    return sum((x >> i) & 1 for i in range(x.bit_length()))


class ReconsiderTests(unittest.TestCase):
    def verify_boards(self, start, *parts):
        # Flatten the observed external drives on each rectangle. No reset,
        # reinitialization or drain operation between successive frames.
        for j, board in enumerate(BOARDS):
            f = Frame(board, tuple(u[j] for r in parts for u in r.drives), ())
            tr = by_order(f, start[j])
            self.assertIsNotNone(tr)
            self.assertEqual(tr, by_changes(f, start[j]))
            self.assertEqual(tr.final, parts[-1].final[j])
            out = f.run(start[j])
            self.assertEqual((out.state, out.mergers), (tr.final, tr.mergers))
            visits = [a[j] for r in parts for a in r.activity]
            for i, times in enumerate(tr.times):
                self.assertEqual(times, sum(((a >> i) & 1) << t for t, a in enumerate(visits)))

    def test_fixed_connections(self):
        self.assertEqual((len(LINKS), len(set(LINKS))), (22, 22))
        self.assertEqual(sum(link.target == M for link in LINKS), 11)
        self.assertEqual({(link.board, link.tick, link.site) for link in LINKS if link.target == M},
                         {(W, 12, 1)})
        for ab, f in CHECK.items():
            self.assertEqual(f.links, CHECK[0, 0].links)
            self.assertEqual(len(f.base), 35)
            self.assertEqual(sum(count(x) for row in f.base for x in row), 9)
            self.assertTrue(all(row[M] == 0 for row in f.base))
            self.assertEqual([t for t, row in enumerate(f.base) if row[S]],
                             sorted([2, 3 if ab[0] else 6, 4 if ab[1] else 8, 9]))
            self.assertTrue(all(row[1:] == ref[1:] for row, ref in zip(f.base, CHECK[0, 0].base)))
        with self.assertRaises(ValueError):
            plan(CHECK[0, 0].base, (Link(1, W, 1, 1, M, 0),))
        with self.assertRaises(ValueError):
            plan(CHECK[0, 0].base, (Link(1, W, 1, 2, M, 7),))
        with self.assertRaises(ValueError):
            observe(0, 0, (*LINKS, LINKS[0]))

    def test_transition(self):
        costs = Counter()
        copies = Counter()
        for (q, m), w, ab, z in product(STATES, range(2), PAIRS, range(8)):
            s = code(q, m, w, z)
            r = run(CHECK[ab], s)
            self.verify_boards(s, r)
            self.assertEqual((r.samples(), visible(r.final)), specification(q, m, w, ab))
            commit = r.samples()[4]
            self.assertEqual(r.activity[26][M] >> 11, commit & r.final[H])
            touched = 0
            for t, row in enumerate(r.activity):
                touched |= row[M]
                if t < 13:
                    self.assertFalse(row[M])
            self.assertEqual(touched, 4095*commit)
            work = [sum(map(count, col)) for col in zip(*r.activity)]
            costs[sum(work[:M]), work[M]] += 1
            copies[sum(count(x) for row in r.drives for x in row)-9] += 1
        self.assertEqual(costs, {(15, 0): 128, (17, 0): 128, (19, 0): 128, (24, 30): 16,
                                 (24, 31): 16, (25, 30): 48, (25, 31): 48})
        self.assertEqual(copies, {1: 128, 2: 128, 4: 128, 18: 128})
        print(f"512 transitions; changes (outside, protected): {dict(costs)}; copies: {dict(copies)}")

    def test_from_blank(self):
        n = repairs = 0
        errors = [0]*4
        for history in product(PAIRS, repeat=4):
            first, *rest = history
            q = p = last = first[0] & first[1]
            parts = [run(START[first])]
            self.assertEqual(len(parts[0].activity), 96)
            self.assertEqual(parts[0].final, code(q, 0, 0))
            for ab in rest:
                r = run(CHECK[ab], parts[-1].final)
                parts.append(r)
                e = ab[0] & ab[1]
                for j, forecast in enumerate((r.samples()[0], last, q, 0)):
                    errors[j] += forecast != e
                new = e if last == e else p
                self.assertEqual(r.samples(), (p, e, p ^ e, last ^ p, p ^ new, new ^ e))
                repairs += p ^ new
                p, last = new, e
            self.verify_boards(EMPTY, *parts)
            n += 1
        self.assertEqual((n, repairs, errors), (256, 66, [276, 288, 288, 192]))
        print(f"{n} histories; {repairs} repairs; errors /768 (policy, last, hold, zero): {errors}")

    def test_observable_states(self):
        reached = {run(f).final for f in START.values()}
        sizes = [len(reached)]
        while True:
            new = {run(f, s).final for f, s in product(CHECK.values(), reached)}
            if new <= reached:
                break
            reached |= new
            sizes.append(len(reached))
        self.assertEqual(sizes, [2, 6, 10, 14, 18, 22, 26, 30, 32])
        # Forecast-only partition refinement. The warning bit is hidden here.
        classes = dict.fromkeys(reached, 0)
        counts = []
        while True:
            signatures, partition = {}, {}
            for s in reached:
                key = []
                for f in CHECK.values():
                    r = run(f, s)
                    key.append((r.samples()[0], classes[r.final]))
                partition[s] = signatures.setdefault(tuple(key), len(signatures))
            counts.append(len(signatures))
            if classes == partition:
                break
            classes = partition
        self.assertEqual(counts, [2, 4, 4])
        self.assertEqual(sorted(Counter(classes.values()).values()), [8]*4)
        self.assertEqual(len({(c, s[H] & 1, s[W] & 1) for s, c in classes.items()}), 4)
        print(f"Reachable starts by depth: {sizes}; forecast classes: {counts}")

    def test_cuts(self):
        cuts = [tuple(x for x in LINKS if x != link) for link in LINKS]
        errors = []
        for links in cuts:
            failures = 0
            for (q, m), w, ab in product(STATES, range(2), PAIRS):
                r = run(observe(*ab, links), code(q, m, w))
                failures += (r.samples(), visible(r.final)) != specification(q, m, w, ab)
            errors.append(failures)
        self.assertEqual(errors, [16, 12, 24, 32, 32, 32, 16, 4, 16, 12]+[16]*11+[4])
        print(f"Single connection deletions: {sum(errors)}/{64*len(cuts)} failures; per cut {errors}")

        # Can a decision still be made if we break just the actuator? What
        # happens if the issued bit never returns to the working switch?
        missed = stale = extra = ignored = 0
        for (q, m), w, ab in product(STATES, range(2), PAIRS):
            s = code(q, m, w)
            taps, result = specification(q, m, w, ab)
            blocked = run(observe(*ab, tuple(x for x in LINKS if x.target != M)), s)
            self.assertEqual(blocked.samples(), taps)
            self.assertFalse(any(row[M] for row in blocked.activity))
            missed += blocked.final[M] != result[M]
            cut = run(observe(*ab, tuple(x for x in LINKS if x.board != M)), s)
            self.assertEqual((cut.samples(), cut.final[M]), (taps, result[M]))
            stale += (cut.final[H] & 1) != result[H]
            broken = run(CHECK[ab], (0, s[H] ^ 1, w, s[M]))
            self.assertEqual(broken.samples()[1:3], (taps[1], 1-taps[2]))
            extra += broken.samples()[4] > taps[4]
            ignored += broken.samples()[4] < taps[4]
        self.assertEqual((missed, stale, extra, ignored), (16, 4, 16, 16))
        print(f"Actuator cut: {missed} missed; return cut: {stale} stale; corrupt H: +{extra}/-{ignored}")

    def test_source_assumption(self):
        # Exhaust every binary observation history of length ten for both
        # initial forecasts. Inputs 00 and 11 encode the two readings.
        total = eligible = flips = 0
        errors, good, latent, endpoint = ([0]*3 for _ in range(4))
        cache = {}
        for initial, seq in product(range(2), product(range(2), repeat=10)):
            y = 1-initial  # Evaluation label only. Never an argument to the controller.
            ok = seq[:2] == (y, y) and all(y in seq[i-1:i+1] for i in range(1, len(seq)))
            total += 1
            eligible += ok
            state = run(START[initial, initial]).final
            last = initial
            for e in seq:
                if (state, e) not in cache:
                    cache[state, e] = run(CHECK[e, e], state)
                r = cache[state, e]
                for j, forecast in enumerate((r.samples()[0], last, initial)):
                    errors[j] += forecast != e
                    if ok:
                        good[j] += forecast != e
                        latent[j] += forecast != y
                if ok:
                    flips += r.samples()[4]
                state, last = r.final, e
            if ok:
                for j, forecast in enumerate((state[H] & 1, last, initial)):
                    endpoint[j] += forecast != y
        self.assertEqual((total, errors), (2048, [10240]*3))
        self.assertEqual((eligible, flips, good), (110, 110, [480, 588, 840]))
        self.assertEqual((latent, endpoint), ([220, 328, 1100], [0, 42, 110]))
        print(f"Unrestricted {total} histories: {errors} errors /20480 (policy, last, hold)")
        print(f"Restricted {eligible}: reading {good}, target {latent}, endpoint {endpoint}")
        # Two consecutive bad readings and a genuine change start identically.
        for seq, changes in (("1100", [0, 1, 0, 1]), ("1111", [0, 1, 0, 0])):
            state = run(START[0, 0]).final
            for e, change in zip(seq, changes):
                r = run(CHECK[int(e), int(e)], state)
                self.assertEqual(r.samples()[4], change)
                state = r.final


if __name__ == "__main__":
    unittest.main()
