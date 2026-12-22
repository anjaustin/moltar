"""Red-team controls that require neither checkpoint nor native binaries."""
from collections import Counter
import hashlib
from itertools import product
import json
import os
import struct
import unittest

import cross
import cross_live
import cross_report
import live
import reread


class PairedControls(unittest.TestCase):
    def test_inputs(self):
        rows = cross.cases()
        prior = {(r["question"], *r["docs"]) for f in ("replies", "endings", "facts")
                 for line in (cross.HERE / (f+".jsonl")).read_text().splitlines() for r in [json.loads(line)]}
        fresh = {(q, *r["docs"]) for r in rows for q in r["questions"]}
        self.assertEqual(len(prior), 191)
        self.assertEqual(len(fresh), 160)
        self.assertFalse(prior & fresh)
        self.assertEqual(Counter(r["rotation"] for r in rows), {k: 10 for k in range(4)})
        for j in range(0, 40, 10):
            group = rows[j:j+10]
            self.assertEqual(len({tuple(r["questions"]) for r in group}), 1)
            for r in group[:6]:
                self.assertEqual(r["target"], group[0]["target"])
                clean = group[r["i"] % 2]
                self.assertEqual([doc.split(" The inventory")[0] for doc in r["docs"]], clean["docs"])
            self.assertEqual(group[1]["docs"][0], group[6]["docs"][0])
            self.assertEqual(group[1]["docs"][1].replace("None belong", "Exactly 2 belong"), group[6]["docs"][1])
            total, count = group[1]["target"]
            self.assertEqual([r["target"] for r in group[6:]],
                             [[total-2, count], [total+6, count+1], ["unknown", count], ["conflict", count]])

    def test_two_components(self):
        for q, accepted in enumerate(({"SS"}, {"SS"}, {"SM", "SS"}, {"MS", "SS"})):
            for x, y in product("SMC", repeat=2):
                self.assertEqual(cross.passed(x+y, q), x+y in accepted)
                self.assertFalse(cross.passed(x+y+"!", q))

        def assess(a, b):
            row = {k: dict(endings=[dict(marks=m)], selected={"full": 0})
                   for k, m in zip(cross.NAMES, ("SS", "SM", a, b))}
            outcome = cross.outcomes(row, "full")
            return outcome["separate"], outcome["pooled"]

        self.assertEqual(assess("SM", "MS"), (True, True))
        self.assertEqual(assess("MS", "SM"), (False, True))
        self.assertEqual(assess("SS", "CS"), (False, False))
        self.assertEqual(assess("SS!", "MS"), (False, False))

    def test_schedule(self):
        rows = list(cross_live.schedule())
        self.assertEqual(len(rows), 160)
        self.assertEqual(len({(r["i"], r["policy"], r["stream"]) for r in rows}), 160)
        for j in range(4):
            counts = Counter((r["policy"], r["stream"]) for r in rows[j::4])
            self.assertEqual(sorted(counts.values()), [10]*4)

    def test_probe_worker(self):
        stats = {}
        expected = []
        with live.verifier(True, stats) as fd:
            for case, score in zip(cross.probes(), cross.paired_checks()):
                for member in ("good", "bad"):
                    for docs in (case["docs"], case["docs"][::-1]):
                        fields = [case["question"], *docs, case[member]]
                        parts = [field.encode() for field in fields]
                        for part in parts:
                            data = struct.pack("=I", len(part)) + part
                            self.assertEqual(os.write(fd, data), len(data))
                        accept = score[member]["checked"]
                        self.assertEqual(os.read(fd, 1), b"1" if accept else b"0")
                        expected.append((accept, [hashlib.sha256(part).hexdigest() for part in parts]))
        self.assertEqual(len(expected), 68)
        self.assertEqual([(x["accept"], x["digests"]) for x in stats["records"]], expected)

    def test_historical_review_inputs(self):
        sheets, old, selected = reread.inputs()
        self.assertEqual(list(map(len, sheets)), [108, 60, 19, 7, 2])
        self.assertEqual(len(old), 196)
        self.assertEqual(len(selected), 224)
        for sheet in sheets:
            for item in sheet.values():
                self.assertIsNone(item["marks"])
                self.assertEqual(set(item), {"docs", "question", "slots", "marks", "answer"})

    def test_last_boundary_and_fallback(self):
        # A false approval of a full answer is different from breaking
        # a previously correct reply, or falling back to a wrong one.
        def reply(marks, approvals):
            ends = [dict(marks=m, checked=a) for m, a in zip(marks, approvals)]
            pick = cross.completion.chosen(ends, "checked")
            return dict(endings=ends, stopped=True, selected={"checked": ends.index(pick)})

        row = dict(i=0, joint=reply(["MS", "SS"], [True, False]), reversed=reply(["CS"], [True]),
                   total=reply(["SM", "CM"], [True, False]), group=reply(["MM"], [False]))
        counts = cross_report.approved([row], "checked")["counts"]
        self.assertEqual([counts[k] for k in ("approved_bad", "shortened_bad", "fixed", "broken")],
                         [2, 1, 1, 1])


class RedTeamLedger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(s) for s in (cross.HERE / "cross.jsonl").read_text().splitlines()]

    def test_each_prefix(self):
        cases = cross.cases()
        self.assertEqual(len(cases), len(self.rows))
        for case, row in zip(cases, self.rows):
            self.assertEqual(case, {k: row[k] for k in case})
            self.assertEqual(sorted(row["passages"]), [0, 1])
            docs = [row["docs"][i] for i in row["passages"]]
            for q, name in enumerate(cross.NAMES):
                a = row[name]
                seq = a["endings"]
                text = a["answer"].encode()
                offset = tokens = 0
                for e in seq:
                    self.assertGreater(e["end"], offset)
                    self.assertGreater(e["tokens"], tokens)
                    offset, tokens = e["end"], e["tokens"]
                    value = text[:offset].decode()
                    self.assertRegex(e["marks"], "^[SMC][SMC]!?$")
                    request = row["questions"][q]
                    verdict = cross.facts.assess(request, docs, value)
                    if not value.endswith((".", "?", "!")):
                        self.assertEqual(offset, len(text))
                        verdict.update(coverage=False, checked=False)
                    self.assertEqual(verdict, {k: e[k] for k in verdict})
                self.assertEqual(offset, len(text))
                limit = 96 if q < 2 else 48
                self.assertLessEqual(tokens + a["stopped"], limit)
                if not a["stopped"]:
                    self.assertEqual(tokens, limit)
                expected = dict(first=0, full=len(seq)-1)
                for p in ("coverage", "checked"):
                    expected[p] = next((j for j,e in enumerate(seq) if e[p]), len(seq)-1)
                self.assertEqual(expected, a["selected"])

    def test_primary_result(self):
        summary = cross.summary(self.rows)
        for group, expected in (("ordinary", (7,15,13)), ("joined", (7,11,10)),
                                ("split", (0,4,3)), ("challenge", (2,1,2)), ("all", (9,16,15))):
            table = summary[group]["full"]
            self.assertEqual(tuple(table[k] for k in ("joint","reversed","separate")), expected)
        result = cross_report.compare(self.rows)["full"]
        self.assertEqual((result["families"], result["challenge_regressions"]), (1, 1))
        self.assertFalse(result["criterion"])

    def test_failure_reproduction(self):
        # These assertions describe the frozen checker. A proposed fix needs
        # its own version and held-out cases, preserving this historical replay.
        probes = cross.paired_checks()
        self.assertEqual(sum(e["bad"]["checked"] for e in probes), 13)
        self.assertEqual(sum(e["good"]["checked"] for e in probes), 13)
        review = cross_report.approved(self.rows, "checked")
        self.assertEqual([review["counts"][k] for k in ("endings", "approved", "approved_bad",
                                                       "shortened", "shortened_bad", "broken")],
                         [284, 69, 7, 8, 2, 0])
        self.assertEqual([(x["i"], x["question"]) for x in review["errors"] if x["early"]],
                         [(26, "total"), (36, "group")])
        for name in ("reversed", "total"):
            clean, overlap = [self.rows[i][name] for i in (31,36)]
            self.assertEqual(clean["answer"], overlap["answer"])
            self.assertTrue(clean["endings"][-1]["checked"] and overlap["endings"][-1]["checked"])
            self.assertEqual([a["endings"][-1]["marks"] for a in (clean, overlap)], ["SS", "CS"])
