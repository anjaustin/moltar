"""Recompute decisions from raw token scores and both clock orders."""
from itertools import zip_longest
import json
from math import fsum
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import d, e, p0, r
import development
import checked
import p1


def compare(normal, shadow, left, right):
    # Hold the literal clocks fixed, measure the preference swing in log space.
    self_gap = fsum(normal[left])-fsum(normal[right])
    alt_gap = fsum(shadow[left])-fsum(shadow[right])
    swing = self_gap-alt_gap
    return None if abs(swing) < 1 else int(swing < 0)


class Panels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.guards, cls.records, cls.probes, cls.checks, cls.audit_probes = ev.load()
        cls.votes = ev.probe_votes(cls.probes)
        cls.memory = d.history()[0]

    def test_frozen_assignment(self):
        self.assertEqual(d.locked(), "65de56d5daab377ee422158891edd75866e216481e3736cb2d0b6728c7c0888c")
        self.assertEqual(len(self.rows), 1728)
        self.assertEqual(len(self.guards), 1152)
        self.assertEqual(len(self.checks), 144)
        self.assertEqual(len(self.probes), 24)
        self.assertEqual(e.digest(self.memory.snapshot()),
                         "6be6acd1868a48f325bb0d5ccd9a381e898e9459725997ea7639639155530288")
        self.assertEqual(p1.calibration(), self.votes)

    def test_disjoint_blocks(self):
        _, old_ids, old_times = d.history()
        buses, clocks = set(old_ids), set(old_times)
        for start in range(0, len(self.rows), 24):
            block = self.rows[start:start+24]
            self.assertEqual(len({(u["panel"], u["block"]) for u in block}), 1)
            ids = {k for row in block for k in re.findall(r"\b\d{4}\b", row["body"])}
            times = {t for row in block for t in re.findall(r"\d\d:\d\d", row["body"])}
            self.assertEqual((len(ids), len(times)), (2,4))
            self.assertTrue(ids.isdisjoint(buses) and times.isdisjoint(clocks))
            self.assertEqual(len({t[:2] for t in times}), 1 if block[0]["block"]%2 else 4)
            buses.update(ids)
            clocks.update(times)

    def test_matched_reversals_and_grades(self):
        for start in range(0, len(self.rows), 6):
            a,b,c,x,y,z = self.rows[start:start+6]
            self.assertEqual(a["gold"], c["gold"])
            self.assertEqual(b["gold"], x["gold"])
            self.assertNotEqual(a["gold"], x["gold"])
            self.assertEqual(a["gold"], y["gold"])
            self.assertEqual(x["gold"], z["gold"])
            self.assertEqual(d.parse(a).clocks, d.parse(x).clocks)
            self.assertEqual(r.exchanged(d.parse(a)).sentence, d.parse(b).sentence)
            self.assertEqual(d.parse(a).sentence, d.parse(c).sentence)
        for row in self.rows:
            case = d.parse(row)
            if row["panel"] == "new":
                self.assertEqual(e.inspect(case.route, case.body).status, "ABSTAIN")
                first = case.sentence.split(" ", 2)[2].startswith((
                    "has shifted to ", "now departs at ", "departs at ", "will use "))
                expected = case.clocks[0 if first else 1]
            else:
                expected = p0.literal(case)
            self.assertEqual(row["gold"], expected)

    def test_every_comparison(self):
        bank = {}
        for phrase, pairs in self.probes.items():
            ballots = [compare(x["scores"], y["scores"], a, b)
                       for (_,a,b),(x,y) in zip_longest(r.PROBES, pairs)]
            self.assertEqual(tuple(ballots), self.votes[phrase])
            bank[phrase] = next((i for i in (0,1) if ballots.count(i) >= 6), None)
        for i,row in enumerate(self.rows):
            case = d.parse(row)
            record = self.records[i]
            original = record["original"]
            previous = e.route(case, e.observe(case, original), self.memory.lessons)
            first, last = re.findall(r"\d\d:\d\d", case.sentence)
            vote = compare(original["scores"][1], record["swapped"]["scores"], first, last)
            adopted = previous.time
            if (previous.reason in ("insufficient experience", "actions disagree") and
                    vote is not None and vote == bank[r.form(case)]):
                adopted = (first,last)[vote]
            predictions, _ = ev.run(case, record, self.votes, self.memory)
            self.assertEqual(predictions["recovered"], adopted, i)
            self.assertEqual(predictions["exchange"], None if vote is None else (first,last)[vote])

    def test_independently_measured_repeats(self):
        for i in range(0, len(self.rows), 3):
            base, flipped, other = [self.records[j] for j in (i,i+1,i+2)]
            self.assertEqual(base["original"]["scores"][1], flipped["swapped"]["scores"])
            self.assertEqual(flipped["original"]["scores"][1], base["swapped"]["scores"])
            self.assertEqual(base["original"]["scores"][1], other["original"]["scores"][1])
            self.assertEqual(base["swapped"], other["swapped"])

    def test_recount(self):
        archive = (d.HERE/"results.jsonl").read_text()
        self.assertEqual(e.compact(ev.evaluate())+"\n", archive)
        results = json.loads(archive)
        for name in d.PANELS:
            counts = results[name]["totals"]["recovered"]
            self.assertEqual(sum(counts.get(k, 0) for k in ("right","wrong","withheld")), 576)
        self.assertEqual(results["controls"], {"TIME":144,"UNKNOWN":72,"CONFLICT":72,"ABSTAIN":864})

    def test_exposed_replay(self):
        old = development.replay(self.votes)
        self.assertEqual(old["rewrite"]["fill_wrong"], 14)
        self.assertEqual(old["familiar"]["p0_withheld"], 14)
        self.assertEqual(old["rewrite"]["p0_withheld"], 388)
        self.assertEqual(sum(x["new_right"] for x in old.values()), 402)
        self.assertEqual(sum(x["p1_right"] for x in old.values()), 1536)
        self.assertEqual(sum(x["final_right"] for x in old.values()), 1536)

    def test_separate_safeguard_replay(self):
        results = json.loads((d.HERE/"checked.jsonl").read_bytes())
        self.assertEqual(checked.report(), results)
        self.assertEqual(sum(panel["reasons"].get("explicit withdrawal", 0)
                             for panel in results["panels"].values()), 288)
