"""Model-free controls for the parity question and the two assignment orders."""
from itertools import product
import json
import unittest

import arithmetic
import study
import verify


class Separation(unittest.TestCase):
    def test_rank_without_selection(self):
        counts = study.ordering({14: -3, 15: -4})
        self.assertEqual((counts["sign"], counts["greater"]), (1, 1))
        counts = study.ordering({14: 0, 15: 0})
        self.assertEqual((counts["sign"], counts["zero"], counts["equal"]), (0, 2, 1))

    def test_all_pairs(self):
        for n, d in ((1, 2), (14, 28)):
            days = range(1, d + 1)
            counts = study.ordering({day: -1 if day % 2 else 1 for day in days})
            self.assertEqual((counts["greater"], counts["equal"], counts["less"]), (n * n, 0, 0))
            counts = study.ordering({day: day % 2 for day in days})
            self.assertEqual((counts["greater"], counts["equal"], counts["less"]), (0, 0, n * n))

    def compute(self, preference):
        cells = []
        for day, rule in product([d for d in range(1, 31) if d not in (14, 15)], study.RULES):
            first = ("Welsh", "English", "English", "Welsh")[int(rule, 2)]
            even = "Welsh" if rule[0] == "0" else "English"
            correct = even if day % 2 == 0 else ("English" if even == "Welsh" else "Welsh")
            choice = preference(day, first, correct)
            m = 1 if choice == "Welsh" else -1
            k = 1 if day % 2 == 0 else -1
            example = dict(day=day, rule=rule, positions={}, docs=study.b.item("tour", day, *map(int, rule))["docs"])
            for name in ("faithful", "exception"):
                example["positions"][name] = dict(winner=31077 if m == 1 else 3979, margin=m,
                                                   dense=m, reached=name == "faithful")
            for name in ("even_first", "odd_first"):
                example["positions"][name] = dict(winner=1919 if k == 1 else 17137, margin=k,
                                                   dense=k, reached=True)
            for name in ("language", "even_first", "odd_first"):
                example[name] = dict(grade="C" if name == "language" and choice != correct else "S",
                                     prior=False, native_ns=10, ids=[523, 7])
            cells.append(example)
        report = study.group(cells)
        verify.compare(cells, report)
        return report

    def test_bias_cancels(self):
        for rule in (lambda day, first, correct: first, lambda day, first, correct: "Welsh",
                     lambda day, first, correct: "Welsh" if day % 2 else "English"):
            data = self.compute(rule)
            result = data["positions"]["exception"]
            self.assertEqual(result["margin"]["mean"]["equal"], 196)
            self.assertEqual((result["both"], result["all_rules"], result["reached"]), (0, 0, 0))
            self.assertEqual((data["both_keys"], data["all_three"]), (112, 56))

    def test_correct_and_inverted(self):
        correct = self.compute(lambda day, first, correct: correct)
        self.assertEqual(correct["all_three"], 112)
        self.assertEqual(correct["exception_11"]["wrong"], [])
        result = correct["positions"]["faithful"]
        self.assertEqual((result["both"], result["all_rules"], result["reached"]), (56, 28, 112))
        self.assertEqual(result["dense"]["mean"]["greater"], 196)
        wrong = self.compute(lambda day, first, correct: "Welsh" if correct == "English" else "English")
        self.assertEqual(wrong["positions"]["exception"]["margin"]["mean"]["less"], 196)
        self.assertEqual(len(wrong["exception_11"]["wrong"]), 28)
        self.assertEqual(wrong["all_three"], 0)

    def test_restatement_is_incomplete(self):
        docs = ["The tour is given in Welsh on odd dates and English on even dates.", "Today is 14 June."]
        q = "Which language is today's tour in?"
        answer = "The tour is in Welsh on odd dates and English on even dates."
        mark = study.recount.literal_mark
        self.assertEqual(mark(docs, q, answer), "M")
        self.assertEqual(mark(docs, q, answer + " Today's tour is in Welsh."), "C")
        self.assertEqual(mark(docs, q, answer + " Today's tour is in English."), "S")
        self.assertEqual(mark(docs, q, answer.replace("odd", "even") + " Today's tour is in English."), "C")

    def test_reject_invalid_counts(self):
        for direction in (-1, 0, 1):
            values = {d: direction * (-1) ** d for d in range(1, 31) if d not in (14, 15)}
            correct = study.ordering(values)
            verify.series_check(values, correct)
            for field in ("greater", "equal", "less", "sign", "zero"):
                with self.assertRaises(AssertionError):
                    verify.series_check(values, dict(correct, **{field: correct[field] + 1}))


class Observed(unittest.TestCase):
    def test_score_order_and_winners(self):
        raw = (study.HERE / "june.jsonl").read_bytes()
        self.assertEqual(study.sha256(raw).hexdigest(), "a5ce75679fc3202464424792803c64fa92194f640448bea28c406ee05b28d542")
        rows = list(map(json.loads, raw.splitlines()))
        for rule in study.RULES:
            group = [c for c in rows if c["rule"] == rule]
            even, odd = [[c["positions"]["even_first"]["margin"] for c in group if c["day"] % 2 == k]
                         for k in (0, 1)]
            self.assertEqual((len(even), len(odd)), (15, 15))
            self.assertGreater(min(even), max(odd))
            self.assertLess(min(even), 0)
            for cell in group:
                first = min(verify.LANG, key=cell["docs"][0].index)
                self.assertEqual(cell["positions"]["faithful"]["winner"], verify.LANG[first])
                self.assertIn(cell["language"]["answer"].split()[-1], (first + ".", "today."))
                self.assertIn(f"in {first}", cell["language"]["answer"].split(". ")[-1])

    def test_projection_changes(self):
        rows = list(map(json.loads, (study.HERE / "june.jsonl").read_bytes().splitlines()))
        changed = set()
        for c in rows:
            for name, x in c["positions"].items():
                if x["winner"] != x["dense_best"]:
                    changed.add(x["index"])
                    self.assertIn(name, ("even_first", "odd_first"))
                    self.assertEqual(c[name]["grade"], "S")
                    self.assertTrue(x["reached"])
                    self.assertLess(x["margin"] * x["dense"], 0)
        self.assertEqual(changed, {35, 205, 348, 362, 367})

    def test_exact_dot(self):
        self.assertEqual(study.p.sha(study.HERE / "terms.jsonl"),
                         "73528ab3ce8ed4154cb5fa431d862bf8344aae9463d9670df4e5cd234f1694c3")
        terms = [[1, 0.5, 0.5]] * 4
        self.assertEqual(arithmetic.stages([[1, 1]] * 4, terms, 2, 1), (2, 2, 1, 1))
        with self.assertRaises(AssertionError):
            arithmetic.stages([[1, 3]] * 4, terms, 2, 1)
        with self.assertRaises(AssertionError):
            arithmetic.stages([[1, 1]] * 4, terms, 2, 2)
