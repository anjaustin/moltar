"""Model-free controls for transfer, including perfectly consistent inversions."""
from itertools import product
from hashlib import sha256
import json
import unittest

import arithmetic_check
import pairing
import transfer as t
import verify


class TestTransfer(unittest.TestCase):
    def test_no_orientation_from_agreement(self):
        for first, second in product((-5.0, 0.0, 3.0), repeat=2):
            decision = pairing.compare(first, second)
            if first == second:
                self.assertIsNone(decision)
            else:
                self.assertEqual(set(decision), {"even", "odd"})
                self.assertEqual(pairing.compare(second, first), decision[::-1])
                self.assertEqual(pairing.compare(first + 20, second + 20), decision)
                self.assertEqual(pairing.compare(-first, -second), decision[::-1])
        self.assertEqual(pairing.compare(-1, -2), ("even", "odd"))
        for x in (None, float("nan"), float("inf"), -float("inf")):
            self.assertIsNone(pairing.compare(x, 0))
            self.assertIsNone(pairing.compare(0, x))

    def test_transform(self):
        for arm, day in product(t.ARMS, range(1, 9)):
            self.assertEqual(t.advance(t.date_text(arm, day)), t.date_text(arm, day + 1))
        for text in [t.date_text(arm, 9) for arm in t.ARMS] + ["Today is 8 June.", "Today is the ninetieth of July."]:
            with self.assertRaises(ValueError):
                t.advance(text)

    def test_claims(self):
        docs = ["The tour is given in German on odd dates and French on even dates.", "Today is the fifth of July."]
        self.assertEqual(t.reference(docs), ("odd", "German"))
        self.assertEqual(verify.literal(docs, "key", "Today's date is odd."), "S")
        self.assertEqual(verify.literal(docs, "key", "Today's date is even."), "C")
        self.assertEqual(verify.literal(docs, "language", "The tour is in German today."), "S")
        partial = "The tour is in German on odd dates and French on even dates."
        self.assertEqual(verify.literal(docs, "language", partial), "M")
        self.assertEqual(verify.literal(docs, "language", partial.replace("even", "odd") +
                                        " Today's tour is in German."), "C")

    def test_complete_synthetic_sets(self):
        for method in ("ordered", "reversed", "flat", "missing"):
            data = []
            for rule, d in product(t.RULES, range(1, 10)):
                text = t.b.item("tour", d, *map(int, rule))["docs"][0]
                bias = -20
                margin = {"ordered": bias + (-1) ** d, "reversed": bias - (-1) ** d,
                          "flat": bias, "missing": None}[method]
                data.append(dict(docs=[text, t.date_text("month", d)], day=d, rule=rule,
                                 key=dict(i=len(data), grade="S" if d % 2 else "C", answer="odd", native_ns=d),
                                 language=dict(grade="C", native_ns=2 * d),
                                 position=dict(reached=margin is not None, margin=margin,
                                               selected=None if margin is None else "odd")))
            t.pair_results(data)
            stats = t.counts(data)
            outcome = {"ordered": "correct", "reversed": "reversed"}.get(method, "withheld")
            self.assertEqual(stats["outcomes"], {outcome: 32})
            self.assertEqual(stats["both"], 0)
            self.assertEqual(stats["same"], 32)
            self.assertEqual(stats["ns"]["delta"], 1)
            mapping = {(x["rule"], x["day"]): x for x in data}
            verify.recount(mapping, stats)
            for field in ("same", "both", "available", "reached", "single", "single_missing"):
                with self.assertRaises(AssertionError):
                    verify.recount(mapping, dict(stats, **{field: stats[field] + 1}))


class Observations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = (t.HERE / "july.jsonl").read_bytes()
        assert sha256(data).hexdigest() == "b9665274a146ae625e03dedfe6e555d1c09322b2bd0a6c7435e6c971096bff84"
        cls.rows = list(map(json.loads, data.splitlines()))

    def test_fresh_forms(self):
        extra = []
        for i, c in enumerate(self.rows, 1):
            for task in ("key", "language"):
                entry = c[task]
                args = c["docs"], task, entry["answer"]
                grade = verify.literal(*args)
                if grade is None:
                    extra.append(i)
                    grade = verify.additional(*args)
                self.assertEqual(grade, entry["grade"])
            self.assertEqual(t.reference(c["docs"])[1], verify.direct(c["docs"]))
        self.assertEqual(extra, [13, 46, 47, 48, 49, 50, 51, 85, 129, 130])
        self.assertEqual(self.rows[128]["key"]["grade"], "S")
        self.assertEqual(self.rows[129]["key"]["grade"], "C")

    def test_coverage_and_orientation(self):
        missing = [i for i, c in enumerate(self.rows, 1) if not c["position"]["reached"]]
        self.assertEqual(missing, [129, 130])
        pairs = [(i, c) for i, c in enumerate(self.rows, 1) if "pair" in c]
        withheld = [i for i, c in pairs if c["pair"]["outcome"] == "withheld"]
        self.assertEqual(withheld, [128, 129, 130])
        self.assertEqual(sum(c["pair"]["outcome"] == "correct" for _, c in pairs), 125)
        for i, c in pairs:
            decision = pairing.compare(c["position"]["margin"], self.rows[i]["position"]["margin"])
            self.assertEqual(decision[0] if decision else None, c["pair"]["inferred"])
            if decision:
                self.assertEqual(c["pair"]["name"], verify.direct(c["docs"]))
            else:
                self.assertIsNone(c["pair"]["name"])

    def test_terms_and_orientation_changes(self):
        self.assertEqual(t.p.sha(t.HERE / "terms.jsonl"),
                         "7d258c998e5679b2c2d0b53704190f168984961d81d00c1ed4342664260e3805")
        counts = arithmetic_check.summarize({"invalid": [None] * 4, "tie": [0] * 4, "flip": [1, 1, -1, -1]})
        self.assertEqual(counts["changes"], [[], ["flip"], []])
        self.assertEqual(counts["stages"][1], {"withheld": 2, "correct": 1})
        self.assertEqual(counts["stages"][2], {"withheld": 2, "reversed": 1})

    def test_corrupt_pair(self):
        group = [c for c in self.rows if c["arm"] == "word"]
        stats = t.counts(group)
        data = {(x["rule"], x["day"]): x for x in group}
        verify.recount(data, stats)
        for name, v in data["10", 3]["pair"].items():
            bad = {k: dict(c, pair=dict(c["pair"])) if "pair" in c else c for k, c in data.items()}
            bad["10", 3]["pair"][name] = "bad" if v is None else None
            with self.assertRaises(AssertionError):
                verify.recount(bad, stats)
