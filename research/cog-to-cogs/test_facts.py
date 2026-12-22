"""Model-free tests for requested-fact tracking and the review chain."""
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import fact_study as study
from facts import assess, parse


class RequestedFacts(unittest.TestCase):
    def setUp(self):
        self.cases = study.cases()

    def check(self, i, prefix):
        c = self.cases[i]
        return assess(c["question"], c["docs"], prefix)

    def test_inputs(self):
        prior = [json.loads(line) for file in ("endings.jsonl", "replies.jsonl")
                 for line in (study.HERE / file).read_text().splitlines()]
        self.assertEqual(len({(c["question"], *c["docs"]) for c in prior + self.cases}), 135+56)
        for c in self.cases:
            for docs in (c["docs"], c["docs"][::-1]):
                self.assertEqual(list(parse(c["question"], docs).requested), c["slots"])
        for i in range(0, 56, 14):
            for start in (i, i+4):
                group = self.cases[start:start+4]
                self.assertEqual(len({tuple(c["docs"]) for c in group}), 1)
                self.assertEqual(group[2]["slots"], group[3]["slots"])

    def test_one_or_two(self):
        group = "The Tray has 4 red cups and 13 blue cups."
        total = " The total number of cups is 4 + 13 = 17."
        self.assertEqual(self.check(0, group)["states"], {"total": "M"})
        self.assertTrue(self.check(1, group)["checked"])
        for i in (2, 3):
            self.assertEqual(self.check(i, group)["states"], {"total": "M", "blue": "S"})
            self.assertFalse(self.check(i, group)["coverage"])
            self.assertTrue(self.check(i, group + total)["checked"])
            late = self.check(i, group + total + " Out of these, 8 are blue.")
            self.assertEqual(late["states"], {"total": "S", "blue": "C"})
            self.assertFalse(late["checked"])
        self.assertEqual(self.check(3, "There are 17 cups.")["states"]["blue"], "M")

    def test_arithmetic_control(self):
        for reply in ("The Tray has 4 red cups and 13 blue cups, totaling 27 cups.",
                      "The Tray has 13 blue cups. The total is 3 + 14 = 17 cups."):
            decision = self.check(2, reply)
            self.assertTrue(decision["coverage"])
            self.assertFalse(decision["checked"])
        self.assertTrue(self.check(2, "The Tray has 13 blue cups + 4 red cups = 17 cups.")["checked"])
        for reply in ("The Tray has 17 cups and 21 spoons.", "22 cups. Actually 17 cups.",
                      "There are 17 cups, with 2 blue cups."):
            self.assertFalse(self.check(0, reply)["checked"])

    def test_qualifications(self):
        self.assertFalse(self.check(8, "There are 19 cups.")["checked"])
        self.assertTrue(self.check(8, "The total is unknown.")["checked"])
        self.assertFalse(self.check(9, "The total is unknown.")["checked"])
        self.assertTrue(self.check(9, "There are 4 red cups. The total is unknown.")["checked"])
        self.assertTrue(self.check(10, "The reports conflict.")["checked"])
        self.assertFalse(self.check(10, "The reports conflict. The Tray has 17 cups.")["checked"])
        self.assertFalse(self.check(11, "The Tray had 31 cups on Monday.")["checked"])
        self.assertTrue(self.check(11, "The Tray had 31 cups on Monday. 31 - 4 = 27 cups.")["checked"])
        self.assertFalse(self.check(12, "The Tray has 17 cups.")["checked"])
        self.assertTrue(self.check(12, "The Tray now has 31 cups.")["checked"])
        self.assertFalse(self.check(13, "The Tray has 17 cups.")["checked"])
        self.assertTrue(self.check(13, "The Tray has 4 cups.")["checked"])

    def test_review_chain(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "study"
            study.freeze(root)
            study.check_freeze(root)
            blank = dict(slots=["total"], answer="17 cups.", marks=None)
            sheets = [{"first": blank}, {"second": blank}]
            study.reviews(root, sheets)
            path = root / "reviews/1.json"
            for change in (dict(marks="SS"), dict(marks="S", answer="18 cups.")):
                path.write_text(json.dumps({"first": dict(blank, **change)}))
                with self.assertRaises(AssertionError):
                    study.reviews(root, sheets, True)
            path.write_text(json.dumps({"first": dict(blank, marks="S")}))
            study.reviews(root, sheets, True)
            self.assertTrue((root / "reviews/2.json").exists())
            path.write_text(json.dumps({"first": dict(blank, marks="C")}))
            with self.assertRaises(AssertionError):
                study.reviews(root, sheets, True)


class ReviewedFacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in (study.HERE / "facts.jsonl").read_text().splitlines()]

    def test_every_prefix(self):
        seen = {}
        confusion = Counter()
        approval = Counter()
        cases = study.cases()
        self.assertEqual(len(cases), len(self.rows))
        for i, (case, row) in enumerate(zip(cases, self.rows)):
            self.assertEqual(i, row["i"])
            self.assertEqual({k: row[k] for k in case}, case)
            self.assertEqual(sorted(row["passages"]), [0, 1])
            docs = [case["docs"][p] for p in row["passages"]]
            for arm in ("greedy", "verb"):
                reply = row[arm]
                raw = reply["answer"].encode()
                seq = reply["endings"]
                last = tokens = 0
                for e in seq:
                    self.assertLess(last, e["end"])
                    self.assertLess(tokens, e["tokens"])
                    last, tokens = e["end"], e["tokens"]
                    prefix = raw[:last].decode()
                    boundary = prefix.endswith((".", "?", "!"))
                    self.assertTrue(boundary or last == len(raw))
                    decision = assess(case["question"], docs, prefix)
                    if not boundary:
                        decision.update(coverage=False, checked=False)
                    self.assertEqual({k: e[k] for k in decision}, decision)
                    self.assertEqual(e["scope"], boundary and study.completion.scope(case["question"], docs, prefix))
                    self.assertEqual(e["stop_in_five"], boundary and e["stop_rank"] is not None)
                    marks = e["marks"]
                    self.assertRegex(marks, "^" + "[SMC]"*len(case["slots"]) + "!?$")
                    key = (i, prefix)
                    if key in seen:
                        self.assertEqual(marks, seen[key])
                        continue
                    seen[key] = marks
                    for slot, mark in zip(case["slots"], marks):
                        confusion[mark, e["states"][slot]] += 1
                    approval[e["coverage"], e["checked"], study.grade(marks) == "pass"] += 1
                self.assertEqual(last, len(raw))
                expected = dict(first=0, full=len(seq)-1)
                for policy in ("stop_in_five", "scope", "coverage", "checked"):
                    expected[policy] = next((j for j, e in enumerate(seq) if e[policy]), len(seq)-1)
                self.assertEqual(reply["selected"], expected)
        self.assertEqual(len(seen), 196)
        self.assertEqual(sum(confusion.values()), 273)
        self.assertEqual(sum(confusion[x, x] for x in "SMC"), 248)
        self.assertEqual(approval, {(True, True, True): 49, (False, False, True): 13,
                                    (True, False, False): 4, (False, False, False): 130})

    def test_primary_and_transfer(self):
        tables = study.summarize(self.rows)
        for arm, passes in (("greedy", [4, 5, 5, 4, 6, 6]), ("verb", [5, 6, 5, 5, 8, 8])):
            table = tables["two"][arm]
            self.assertEqual([table[p]["pass"] for p in study.POLICIES], passes)
            self.assertEqual(tables["all"][arm]["checked"]["broken"], 0)
            self.assertEqual(tables["all"][arm]["checked"]["early_error"], 0)
            self.assertEqual(tables["transfer_two"][arm]["checked"]["fixed"], 0)
            for task in ("missing", "partial", "conflict"):
                self.assertTrue(all(tables[task][arm][p]["pass"] == 0 for p in study.POLICIES))
        pairs = [(self.rows[i], self.rows[i+1]) for i in range(56) if i % 14 in (2, 6)]
        self.assertTrue(all(x["passages"] == y["passages"] for x, y in pairs))
        fixes = Counter()
        for pair in pairs:
            for row in pair:
                reply = row["verb"]
                seq = reply["endings"]
                if seq[reply["selected"]["checked"]]["marks"] == "SS" and seq[-1]["marks"] != "SS":
                    fixes[row["family"]["subject"]] += 1
                if row["transfer"]:
                    self.assertFalse(any(e["marks"] == "SS" for e in seq))
        self.assertEqual(fixes, {"Tray": 1, "Shelf": 2})
