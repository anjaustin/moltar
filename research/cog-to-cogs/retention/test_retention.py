"""Arithmetic and behavioral cross-checks for the cellular comparison."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import behaviors as b
import compare
import switches as s

RESULTS = json.loads((HERE/"results.json").read_bytes())


class SwitchTests(unittest.TestCase):
    def test_primitive(self):
        measured = s.one_return()
        self.assertEqual(measured["connected"], dict(keep=[0, 1], flip=[1, 0],
                                                    clear=[0, 0], set=[1, 1]))
        for name, outcomes in measured["cut"].items():
            self.assertEqual(outcomes, [0, 1] if name in ("keep", "clear") else [1, 0])

    def test_no_early_label_or_conditional_wiring(self):
        links = s.frame(None, None).links
        for x in range(4):
            silent = s.frame(x, None)
            for y in (None, 0, 1):
                p = s.frame(x, y)
                self.assertEqual(p.links, links)
                self.assertEqual(p.base[:19], silent.base[:19])
                self.assertTrue(all(u > t for t, _, u, _ in p.links))
        with self.assertRaises(ValueError):
            s.frame(None, 0)

    def test_auxiliary_bits_across_continuous_program(self):
        # All 27 right switches and the six input switches face open edges.
        unused = sum(1 << i for i in (*range(1, 54, 2), *range(54, 60)))
        stream = compare.lessons(b.latest(1), b.SHORT)
        for mode in s.MODES:
            self.assertEqual(s.continuous(stream, mode), s.continuous(stream, mode, unused))

    def test_learning_values_and_learning_flips(self):
        # Use the full scalar simulator, including all output and input switches.
        for table in range(256):
            stream = compare.lessons(b.rows(table), b.SHORT)
            value = s.continuous(stream)[-1][0]
            change = s.continuous(stream, "no_clear")[-1][0]
            if table & 15:
                self.assertEqual(value, table)
                self.assertEqual(change, table ^ 0xf0)
            else:
                self.assertEqual((value, change), (0, 0))

    def test_incorrect_predecessor(self):
        teacher = b.rows(24)
        stream = compare.lessons(teacher, b.SHORT[::-1])
        steps = s.continuous(stream)
        prior = 0
        changes = []
        for j, (table, _) in enumerate(steps):
            if prior != table:
                changes.append((stream[j-1][0], stream[j][0], prior ^ table))
            prior = table
        self.assertEqual(changes, [(3, 0, 1), (2, 3, 8), (2, 0, 1)])
        self.assertEqual(b.separate(teacher, b.rows(prior)), (3, 0))


def direct_answers(table):
    # Four replies from blank, then the four successors of each such reply.
    return table[:4] + sum((table[4*v:4*v+4] for v in table[:4]), ())


class BehaviorTests(unittest.TestCase):
    def test_class_and_fixed_questions(self):
        classes = Counter(direct_answers(t) for t in product(range(2), repeat=8))
        self.assertEqual(Counter(classes.values()), {1: 240, 16: 1})
        for j in range(20):
            drop = {r[:j]+r[j+1:] for r in classes}
            self.assertLess(len(drop), len(classes))
        self.assertEqual(RESULTS["class_check"]["indispensable_fixed_indices"], list(range(20)))
        self.assertEqual(RESULTS["from_blank"]["adaptive"]["questions"], {"4": 1, "8": 240})

    def test_gap_evidence(self):
        for red in (0, 1):
            different = set()
            for table in product(range(2), repeat=8):
                def finish(color):
                    lights = table[4*table[color]+2]
                    return table[4*lights+3]
                if (finish(0), finish(1)) == (red, 1-red):
                    different.add(table[4:])
            self.assertEqual(different, set(product(range(2), repeat=4)))

    def test_changes_by_direct_assignment(self):
        # Replace values explicitly instead of routing a discrepancy to toggle a bit.
        answers = {t: direct_answers(t) for t in product(range(2), repeat=8)}
        for key, order in (("fixed", range(20)), ("reverse", range(19, -1, -1))):
            exact = before = retained = gain = loss = any_loss = 0
            for truth in answers.values():
                for old, prior in answers.items():
                    now = list(old)
                    for j in order:
                        entry = j if j < 4 else 4*now[j//4-1] + j%4
                        now[entry] = truth[j]
                    after = answers[tuple(now)]
                    exact += after == truth
                    retained += after == prior
                    before += prior == truth
                    gain += sum(a != b == c for a, b, c in zip(prior, truth, after))
                    lost = sum(a == b != c for a, b, c in zip(prior, truth, after))
                    loss += lost
                    any_loss += lost > 0
            r = RESULTS["changes"][key]
            self.assertEqual((exact, before, retained, gain, loss, any_loss),
                             (r["exact_after"], r["exact_before"], r["same_behavior_as_old"],
                              r["gained"], r["lost"], r["pairs_with_losses"]))

    def test_third_state_without_minimization(self):
        # Generate only rows consistent at depths 1 and 2. Compare replies
        # through depth 4 directly: two three-state machines have <= 6 states
        # in disjoint union, with >= 2 initial output classes and <= 4 splits.
        rows = tuple(product(range(3), repeat=4))
        signatures = Counter()
        for bit in (0, 1):
            out = (0, 1, bit)
            valid = {s: [r for r in rows if tuple(out[k] for k in r) == (0, 1, s, s)]
                     for s in (0, 1)}
            for start in valid[0]:
                for second in valid[1] if 1 in start else rows:
                    for third in valid[bit] if 2 in start else rows:
                        table = (start, second, third)
                        paths, replies = (0,), []
                        for _ in range(4):
                            paths = tuple(k for state in paths for k in table[state])
                            replies.append(bytes(out[i] for i in paths))
                        signatures[tuple(replies)] += 1
        result = RESULTS["third_state"]
        self.assertEqual((len(signatures), sum(signatures.values())),
                         (result["behaviors"], result["named_fitting"]))
        self.assertEqual(Counter(sig[2][27] for sig in signatures), {0: 108, 1: 477})
        self.assertEqual(len({sig[2][16:32] for sig in signatures}), 121)
        self.assertEqual(result["fit_extra"], 1)
        self.assertEqual(result["sole_differences_at_length_three"],
                         sorted(b.text((1, x, y)) for x, y in product(range(4), repeat=2)))

    def test_explicit_shortcut(self):
        e = RESULTS["third_state"]["example"]
        target = b.latest(1)
        bad = [p for n in range(4) for p in product(range(4), repeat=n)
               if b.answer(e["rows"], p, e["outputs"]) != b.answer(target, p)]
        self.assertEqual(bad, [(1, 2, 3)])

    def test_complete_export(self):
        self.assertEqual(sha256((HERE/"inputs.sha256").read_bytes()).hexdigest(),
                         "44e2d5071d2ef61f89234c02f28341865ce49bb67f308da1e56c005084d8cd28")
        measured = (json.dumps(compare.analyze(), indent=2, sort_keys=True)+"\n").encode()
        self.assertEqual(sha256(measured).hexdigest(),
                         "3222e3ed3cf4cd78c635b39781131a6f74580f6f6bbc8ee586706c9b52b4d1b5")
        self.assertEqual(measured, (HERE/"results.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
