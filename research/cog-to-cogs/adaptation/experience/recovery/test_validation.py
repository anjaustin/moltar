"""Regression coverage for the separately locked follow-up and live entry point."""
from argparse import Namespace
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shapes
import validation as v
from validation import d, e, p1, r, verified


class FollowUp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.controls, cls.observations, cls.audit = v.load()
        cls.memory = p1.seed()

    def test_freeze_and_new_teaching(self):
        self.assertEqual(v.locked(), "9d87b1e6c17f072195611b80e988346227f6c032715eeccf02d22b359950c0d2")
        records = self.memory.lessons
        self.assertEqual(records[:128], d.history()[0].lessons)
        self.assertEqual(len(records), 140)
        self.assertEqual(len({x.trace.group for x in records[128:]}), 12)
        self.assertEqual(sorted(Counter(x.trace.text for x in records[128:]).values()), [6,6])
        self.assertEqual(len(e.compact(self.memory.snapshot()))+1, 126616)

    def test_validation_disjoint_and_balanced(self):
        used, previous = v.available()
        layouts = Counter()
        for block, examples in groupby(self.rows, key=lambda x:x["block"]):
            group = list(examples)
            self.assertEqual(len(group), 48)
            docs = [d.parse(row) for row in group]
            self.assertEqual({r.form(case) for case in docs}, r.FORMS)
            ids = {x for c in docs for x in re.findall(r"Bus (\d+)", c.body)}
            clocks = {x for c in docs for x in e.CLOCK.findall(c.body)}
            self.assertTrue(used.isdisjoint(ids))
            self.assertTrue(previous.isdisjoint(clocks))
            self.assertEqual(len(ids), 3 if block%4 else 1)
            used.update(ids)
            previous.update(clocks)
            first = docs[0]
            left, right = [int(t[:2])*60+int(t[3:]) for t in first.clocks]
            self.assertIn(right-left, (1,60))
            layout = first.line if len(ids) > 1 else 0
            layouts[layout,len(first.route),right-left] += 1
            for x,y in zip(docs[::2],docs[1::2]):
                self.assertEqual(x.clocks, y.clocks[::-1])
                self.assertEqual(r.form(x), r.form(y))
        self.assertEqual(len(layouts), 16)
        self.assertEqual(set(layouts.values()), {1})

    def test_live_replay_and_answer_key(self):
        # Check the two directions independently of the assignments in the generator.
        from grade_memory import literal
        votes = p1.calibration()
        totals = Counter()
        for i,row in enumerate(self.rows):
            case = d.parse(row)
            if r.form(case) in e.UPDATES:
                expected = literal(case)
            else:
                starts = ("has shifted from ", "used to depart at ", "no longer leaves at ",
                          "has replaced ")
                expected = case.clocks[int(case.sentence.split(" ", 2)[2].startswith(starts))]
            self.assertEqual(row["gold"], expected)
            record = self.observations[i]
            calls = []
            def original(x):
                self.assertEqual(x, case)
                calls.append("prefix")
                return record["original"]
            def swapped(x):
                self.assertEqual(x, r.exchanged(case))
                calls.append("swap")
                return record["swapped"]
            out = verified.decide(self.memory, case.route, case.body, original, swapped, votes)
            if out.decision.reason in ("explicit withdrawal", "verified role"):
                self.assertEqual(calls, [])
            elif out.gap is not None:
                self.assertEqual(calls, ["prefix", "swap"])
            else:
                self.assertEqual(calls, ["prefix"])
            self.assertEqual(out.decision.sources, (case.line,))
            totals[v.ev.status(out.decision.time, expected)] += 1
        summary = json.loads((v.FOLDER/"results.jsonl").read_bytes())["totals"]["verified140"]
        self.assertEqual(totals, {k:n for k,n in summary.items() if k != "pairs"})

    def test_default_and_saved_bank(self):
        def ask(text, path=None):
            return p1.live(Namespace(command="ask",route="8282",evidence=text,model=None,memory=path))
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)/"bank.json"
            self.memory.save(dst)
            query = "Bus 8282 had 10:40 replaced by 12:40."
            self.assertEqual(ask(query), ask(query,dst))
            self.assertEqual(ask(query,dst)["time"], "12:40")
            self.assertEqual(ask("Bus 8282 has shifted to 12:40 from 10:40.",dst)["status"], "ABSTAIN")
            self.assertEqual(ask(query+" Cancelled.",dst)["status"], "ABSTAIN")
            with self.assertRaises(FileExistsError):
                self.memory.save(dst)

    def test_shape_diagnosis_keeps_old_grade(self):
        data = shapes.recount()
        self.assertEqual(data["differences"]["primary vs audit"], 114)
        self.assertEqual(data["differences"]["primary vs one_prefix"], 0)
        self.assertEqual(data["differences"]["audit vs two_answer"], 0)
        self.assertEqual(data["differences"]["one_prefix vs two_prefix"], 114)
        self.assertEqual(data["neighbors"]["changed_members"], 38)
        self.assertFalse(json.loads((v.HERE/"results.jsonl").read_bytes())["passed"])

    def test_fresh_and_retrospective_recount(self):
        self.assertEqual(e.compact(v.report())+"\n", (v.FOLDER/"results.jsonl").read_text())
        self.assertEqual(e.compact(v.retrospective())+"\n", (v.HERE/"retrospective.jsonl").read_text())
