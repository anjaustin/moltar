"""Generic module tests, counterexamples, and the raw four-bit experiment."""

import unittest
from collections import Counter
from itertools import product

from gpu import encode
from identify import BANK, QUERIES, compile_history, ones, parity
from learn import Program, Wire, learn, lessons, readout, record, simulate
from tables import build


def answers(history, **options):
    program, samples, _ = compile_history(history, **options)
    trace = simulate(program)
    return tuple((trace[t].active >> j) & 1 for t, j in samples), trace


class LearningTests(unittest.TestCase):
    def test_original_arbitrary_prior(self):
        # All prepared masks, feature vectors and label choices. Independently
        # perturb sink orientations; no source can read them.
        for prior, x, y in product(QUERIES, QUERIES, (0, 1, None)):
            h = ((x, y), (x, None), (15, None))
            start = sum(5 << (5*i) for i in range(4) if (prior >> i) & 1)
            start |= sum(18 << (5*i) for i in range(4)) | (0x888 << 20)
            tr = simulate(learn(4, h), start)
            new = prior | x if y == 0 else prior
            self.assertEqual(readout(4, 3, tr), (bool(x & ~prior), bool(x & ~new), new != 15))
            self.assertEqual((record(4, tr[-1].bits), record(4, tr[-1].bits, 0)), (new, new))
            for step in tr:
                self.assertFalse(prior & record(4, step.active))

    def test_original_mistake_bound(self):
        for n in (1, 2, 4, 8, 16, 32, 64):
            full = (1 << n)-1
            for target in (0, full, full//3):
                xs = [1 << j for j in range(n)]
                h = tuple((x, int(bool(x & target))) for x in xs+xs[::-1]+[full])
                tr = simulate(learn(n, h))
                predictions = readout(n, len(h), tr)
                self.assertEqual(sum(p != y for p, (_, y) in zip(predictions, h)), n-ones(target))
                self.assertEqual(record(n, tr[-1].bits), full ^ target)

    def test_witness_limit(self):
        # Teacher-selected negatives encode the mask. For a subset of these
        # points many other monotone disjunctions would also fit the labels.
        for target, query in product(QUERIES, repeat=2):
            h = lessons(target, query)
            self.assertEqual(h[0][0] | h[1][0], 15 ^ target)
            self.assertEqual(readout(4, 3, simulate(learn(4, h)))[-1], bool(query & target))
        self.assertEqual(lessons(15, 3), ((0, 0), (0, 0), (3, None)))
        self.assertEqual(readout(4, 3, simulate(learn(4, lessons(15, 3))))[-1], 1)
        # The empty target is also consistent with two zeros at 0.
        self.assertEqual(3 & 0, 0)

    def test_teacher_isolation(self):
        # Vary each label even for contradictory repeated examples. Check the
        # actual launch bitmap, all wire addresses and observation times.
        for a, b in product(QUERIES, repeat=2):
            ref, points, strobes = compile_history(((a, 0), (b, 0), (6, None)))
            self.assertEqual((points, strobes), ([(13, 31), (39, 31), (65, 31)], [14, 40]))
            for y, z in product(range(2), repeat=2):
                p, q, t = compile_history(((a, y), (b, z), (6, None)))
                self.assertEqual((p.boards, p.links, q, t), (ref.boards, ref.links, points, strobes))
                changes = {k: u ^ v for k, (u, v) in enumerate(zip(p.base, ref.base)) if u != v}
                self.assertEqual(changes, {k+i: sum(8 << (5*j) for j in range(4))
                                           for k, label in zip(t, (y, z)) if label for i in (0, 4, 6, 10)})

    def test_required_evidence_and_freeze(self):
        train = ((2, 0), (4, 0))
        query = ((6, None),)
        out, tr = answers(train+query)
        self.assertEqual(out, (1, 1, 0))
        self.assertEqual(record(4, tr[-1].bits, 0), 14)
        for h in (train[:1], train[1:]):
            self.assertEqual(answers(h+query)[0][-1], 1)
        self.assertEqual(answers(train+query, cut=True)[0], (1, 1, 1))
        self.assertEqual(answers(((2, "withhold"), (4, "withhold"))+query)[0], (1, 1, 1))
        for t, step in enumerate(tr):
            if record(4, step.active, 0):
                self.assertIn(t, (18, 44))
                self.assertEqual(record(4, step.active, 0), record(4, tr[t+1].active, 1))

    def test_corrupted_label(self):
        # Once both labels of the same x have been seen, all candidates
        # are dead. Further clean data cannot revive the discarded truth.
        h = ((2, 1), (2, 0), (1, 1), (8, None))
        result, tr = answers(h)
        self.assertEqual(result, (1, 1, 0, 0))
        self.assertEqual(record(4, tr[-1].bits, 0), 15)
        self.assertTrue(all(record(4, s.active, 0) == 0 for s in tr[52:]))

    def test_two_training_mistakes_are_sharp(self):
        hist = Counter()
        for target, a, b in product(BANK, QUERIES, QUERIES):
            h = ((a, parity(target, a)), (b, parity(target, b)))
            out, tr = answers(h)
            hist[sum(y != p for (_, y), p in zip(h, out))] += 1
            self.assertFalse(tr[-1].pending)
        self.assertEqual(hist, {0: 448, 1: 480, 2: 96})

    def test_no_residual_taps(self):
        for w in (1, 2, 3, 4, 6, 8, 16):
            m = (1 << w)-1
            for x, y in product((0, 1, m), (0, 1, None, "withhold")):
                _, tr = answers(((x, y),), width=w, bank=(0, m))
                self.assertEqual(tr[-1].pending, 0)

    def test_complete_parity_banks(self):
        for w in range(1, 7):
            n = 1 << w
            target = (n-1)//3
            h = tuple((1 << j, (target >> j) & 1) for j in range(w))
            full = (*h, *((x, None) for x in range(n)))
            out, tr = answers(full, width=w, bank=tuple(range(n)))
            self.assertEqual(out[w:], tuple(parity(target, x) for x in range(n)))
            self.assertEqual(record(n, tr[-1].bits, 0), (1 << n)-1-(1 << target))

    def test_bad_programs(self):
        p = learn(1, ((1, None),))
        for wire in (Wire(1, 1, 1, 0), Wire(0, 7, 1, 0), Wire(0, 0, 1, 0), p.links[0]):
            with self.assertRaises(ValueError):
                Program(p.boards, p.base, (*p.links, wire)).check()
        with self.assertRaises(ValueError):
            encode(learn(8, ((0, 1),)))
        with self.assertRaises(ValueError):
            compile_history(((1, 0),), bank=(0, 1, 3))
        with self.assertRaises(ValueError):
            learn(4, ((16, 0),))

    def test_every_small_table(self):
        for width in (1, 2, 3):
            history = [(x, None) for x in range(1 << width)]
            for table in range(1 << (1 << width)):
                program, probes = build(width, (table,)).episode(history)
                tr = simulate(program)
                got = sum(((tr[t].active >> site) & 1) << k for k, (t, site) in enumerate(probes))
                self.assertEqual(got, table)
        with self.assertRaises(ValueError):
            build(2, (16,))

    def test_nonlinear_bank(self):
        # One fixed bank. Each unknown two-input g becomes the three-input
        # function g(a,b) XOR c. The learner never receives a label with c=1.
        tables = [(15 ^ i) << 4 | i for i in range(16)]
        encoder = build(3, tables)
        mistakes = queries = 0
        links = None
        for target in tables:
            history = [(x, target >> x & 1) for x in range(4)]+[(x, None) for x in range(8)]
            program, probes = encoder.episode(history)
            if links is None:
                links = program.links
            self.assertEqual(program.links, links)
            self.assertEqual((sum(g.size for g in program.boards), len(program.base), len(program.links)),
                             (1042, 556, 15184))
            tr = simulate(program)
            outputs = [(tr[t].active >> j) & 1 for t, j in probes]
            mistakes += sum(p != (target >> x & 1) for x, p in enumerate(outputs[:4]))
            self.assertEqual(outputs[4:], [target >> x & 1 for x in range(8)])
            queries += len(outputs[8:])
        self.assertEqual((mistakes, queries), (32, 64))

    def test_padding(self):
        # Duplicating the last function to fill the reduction tree leaves
        # the set of consistent answers unchanged.
        bank = (0, 6, 8)
        enc = build(2, bank)
        self.assertEqual(enc.count, 4)
        for h in bank:
            rows = [(1, (h >> 1) & 1), (3, (h >> 3) & 1), (2, None)]
            p, samples = enc.episode(rows)
            trace = simulate(p)
            t, j = samples[-1]
            self.assertEqual((trace[t].active >> j) & 1, (h >> 2) & 1)


if __name__ == "__main__":
    unittest.main()
