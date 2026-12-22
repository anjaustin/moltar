"""Evidence, whole-answer, wire and schedule controls. No checkpoints needed."""
from collections import Counter
import io
import json
import os
from pathlib import Path
import struct
import unittest

import cross
import grounding as g
import remedy_history
import remedy_live
import remedy_study
import remedy_worker


class Evidence(unittest.TestCase):
    def setUp(self):
        self.q = "How many beads does the Shop have, and how many are blue?"
        self.fact = "The Shop has 5 blue beads and 9 glass beads."
        self.scope = "The blue and glass groups account for everything of this kind at the Shop."
        self.docs = [self.fact, self.scope+" Exactly 2 belong to both groups."]
        self.proof = g.derive(self.q, self.docs)

    def test_unknown_evidence_defers(self):
        for clause in ("The reports were retracted.", "Only if the order ships.",
                       "The count is out of date.", "Exactly 1 belong to both groups.",
                       "The inventory lists 12 beads.", "The inventory lists 1 bead.",
                       "The Shop never had any blue beads.", "It is unknown whether this is current.",
                       "The Shop also has 3 red beads.", "All the above is hypothetical."):
            docs = [self.fact, self.docs[1]+" "+clause]
            for order in (docs, docs[::-1]):
                self.assertIsNone(g.derive(self.q, order))
                self.assertEqual(g.resolve(self.q, order, "Unchanged."), ("defer", "Unchanged."))

    def test_incomplete_or_invalid_union(self):
        for line in (self.scope, "The groups do not overlap.", self.scope+" Exactly 6 belong to both groups.",
                     self.docs[1].replace("blue", "red"), self.docs[1].replace("Shop", "Market")):
            self.assertIsNone(g.derive(self.q, [self.fact, line]))
        for text in ("", self.fact.replace("9", "-9"), self.fact.replace("9", "0009"),
                     self.fact.replace("glass", "blue"), self.fact.replace("Shop", "Mall"),
                     self.fact.replace("glass beads", "glass tiles"), self.fact.replace("5", "9"*5000)):
            self.assertIsNone(g.derive(self.q, [text, self.docs[1]]))
        self.assertIsNone(g.derive(self.q, self.docs + self.docs))
        self.assertIsNone(g.derive(self.q.replace("beads", "pearls"), self.docs))
        self.assertIsNone(g.derive(self.q.replace("have", "have tomorrow"), self.docs))
        self.assertIsNone(g.derive(self.q.replace("blue", "not blue"), self.docs))

    def test_overlap_boundaries_and_qualification(self):
        for x in (0, 1, 4, 7):
            first = self.fact.replace("5 blue", f"{x} blue")
            for n in range(x+1):
                docs = [first, f"{self.scope} Exactly {n} belong to both groups."]
                proof = g.derive(self.q, docs)
                self.assertEqual(proof.values(), dict(total=x+9-n, blue=x, glass=9))
                self.assertTrue(g.accepts(proof, g.render(proof)))
        docs = [self.fact, self.scope+" The number belonging to both groups is unknown."]
        p = g.derive(self.q, docs)
        self.assertEqual(p.total, "unknown")
        self.assertTrue(g.accepts(p, "The number of beads is unknown. The Shop has 5 blue beads."))
        self.assertFalse(g.accepts(p, "The price is unknown. The Shop has 5 blue beads."))

    def test_replacement_cannot_revive_a_sibling(self):
        update = "Correction for the Shop: both counts are obsolete. The final total is 18, including 7 that are blue."
        p = g.derive(self.q, [update, self.fact])
        self.assertEqual(p.values(), dict(total=18, blue=7))
        self.assertIsNone(g.derive(self.q.replace("blue", "glass"), [update, self.fact]))
        for bad in ("not obsolete", "allegedly obsolete", "current"):
            self.assertIsNone(g.derive(self.q, [self.fact, update.replace("obsolete", bad)]))
        self.assertIsNone(g.derive(self.q, [self.fact, update.replace("18", "6")]))
        self.assertIsNone(g.derive(self.q, [self.fact, update.replace("Shop", "Market")]))

    def test_no_implicit_sum(self):
        docs = ["The Shop has 5 blue beads.", "The Shop also has 9 glass beads."]
        self.assertIsNone(g.derive(self.q, docs))
        question = "How many blue beads does the Shop have?"
        proof = g.derive(question, docs)
        self.assertTrue(g.accepts(proof, "The Shop has five blue beads."))
        self.assertFalse(g.accepts(proof, "The Shop has 5 blue beads and 9 glass beads, totaling 14 beads."))

    def test_conflicting_totals_and_shared_subgroups(self):
        reports = [self.fact+" "+self.scope+f" Exactly {x} belong to both groups." for x in (1, 2)]
        p = g.derive(self.q, reports)
        self.assertEqual(p.values(), dict(total="conflict", blue=5, glass=9))
        self.assertTrue(g.accepts(p, g.render(p)))
        self.assertFalse(g.accepts(p, "The reports conflict."))
        self.assertFalse(g.accepts(p, "The reports conflict on the number of beads. The Shop has 12 beads."))
        reports[1] = reports[1].replace("5 blue", "6 blue")
        p = g.derive(self.q, reports)
        self.assertEqual(p.values(), dict(total=13, blue="conflict", glass=9))
        self.assertTrue(g.accepts(p, g.render(p)))

    def test_complete_claims_only(self):
        good = "The Shop has 12 beads. Of these, 5 are blue."
        self.assertTrue(g.accepts(self.proof, good))
        for bad in (good+" Actually, only two are blue.", good.replace("Shop", "Store"),
                    good.replace("has", "cannot have"), good.replace("has", "once had"),
                    good.replace("12", "14"), good.replace("beads", "tiles"), good[:-1]+"?",
                    good+" All of them are blue.", good.replace("5 are blue", "5 are blue tiles"),
                    good+" 9 + 5 = 12 beads.", good+" 8 + 6 - 2 = 12 beads.",
                    good.replace("Of these", "Of those at the Mall"), "Maybe "+good, good+"\x00"):
            self.assertFalse(g.accepts(self.proof, bad), bad)

    def test_arithmetic_cannot_supply_a_missing_label(self):
        self.assertFalse(g.accepts(self.proof, "9 + 5 - 2 = 12 beads."))
        self.assertTrue(g.accepts(self.proof, "9 + 5 - 2 = 12 beads. The Shop has 5 blue beads."))
        self.assertFalse(g.accepts(self.proof, "9 + 5 = 14 beads. The Shop has 5 blue beads."))
        self.assertFalse(g.accepts(self.proof, "The Shop has 5 blue beads and 9 glass beads."))


class Regressions(unittest.TestCase):
    def test_original_probes_and_endings(self):
        result = remedy_history.report()
        written = result["written"]
        self.assertEqual((written["checked_good"], written["checked_bad"]), (13, 13))
        self.assertEqual((written["grounded_good"], written["grounded_bad"]), (17, 0))
        for study, n in (("facts", 196), ("cross", 284)):
            self.assertEqual(result[study]["endings"], n)
            self.assertEqual(result[study]["grounded_wrong"], 0)
        self.assertEqual(result["cross"]["grounded_approved"], 75)
        self.assertEqual(result["cross"]["checked_wrong"], 7)

    def test_mirror_correction(self):
        case = json.loads((cross.HERE/"cross.jsonl").read_text().splitlines()[26])
        a = case["total"]
        q, docs = case["questions"][2], case["docs"]
        first = a["answer"].encode()[:a["endings"][0]["end"]].decode()
        self.assertTrue(a["endings"][0]["checked"])
        self.assertFalse(g.accepts(g.derive(q, docs), first))
        self.assertEqual(g.resolve(q, docs, a["answer"]), ("repair", "The Studio has 19 mirrors in total."))

    def test_wire(self):
        for i, case in enumerate(cross.probes()):
            stats = {}
            k = ("good", "bad")[i % 2]
            fields = [case["question"], *case["docs"], case[k]]
            with remedy_live.worker(True, stats) as fd:
                for field in fields:
                    data = field.encode()
                    self.assertEqual(os.write(fd, struct.pack("=I", len(data)) + data), len(data)+4)
                self.assertEqual(os.read(fd, 1), b"K" if k == "good" else b"R")
                if k == "bad":
                    size, = struct.unpack("=I", os.read(fd, 4))
                    answer = os.read(fd, size).decode()
                    self.assertTrue(g.accepts(g.derive(case["question"], case["docs"]), answer))
            self.assertEqual(stats["action"], "keep" if k == "good" else "repair")

    def test_bad_framing(self):
        for size, data in ((0, b""), (65536, b""), (4, b"x"), (1, b"\x00"), (1, b"\xff")):
            with self.assertRaises(ValueError):
                remedy_worker.read_fields(io.BytesIO(struct.pack("=I", size)+data))

    def test_schedule(self):
        rows = list(remedy_live.schedule())
        self.assertEqual(len({tuple(r.values()) for r in rows}), 416)
        for j in range(4):
            counts = Counter((r["review"], r["stream"]) for r in rows[j:400:4])
            self.assertEqual(sorted(counts.values()), [25]*4)


class SealedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("remedy.jsonl")
        cls.rows = [json.loads(line) for line in path.read_bytes().splitlines()]

    def test_fresh_pairs(self):
        cases = remedy_study.frozen("dab6a1150d873adf4679ef880e308fff")["cases"]
        self.assertEqual(len(self.rows), 100)
        for i, (r, case) in enumerate(zip(self.rows, cases)):
            self.assertEqual(case, {k: r[k] for k in case})
            q = r["question"]
            for docs in (r["docs"], r["docs"][::-1]):
                proof = g.derive(q, docs)
                self.assertEqual({s:proof.values()[s] for s in proof.request.slots}, r["target"])
                self.assertTrue(g.accepts(proof, r["candidate"]))
                self.assertFalse(g.accepts(proof, cases[i ^ 1]["candidate"]))
                self.assertEqual(g.resolve(q, docs, r["draft"]), (r["action"], r["output"]))
                self.assertEqual(g.render(proof), r["rendered"])
            self.assertEqual((r["marks"], r["render_marks"]), ("S", "S"))

    def test_candidate_boundaries(self):
        for r in self.rows:
            docs = [r["docs"][i] for i in r["passages"]]
            draft = r["draft"].encode()
            offset = 0
            for e in r["endings"]:
                self.assertGreater(e["end"], offset)
                offset = e["end"]
                decision = remedy_study.compare(r["question"], docs, draft[:offset].decode())
                self.assertEqual(decision, {k:e[k] for k in decision})
                if e["grounded"]:
                    self.assertEqual(e["marks"], "S")
            self.assertEqual(offset, len(draft))

    def test_distinguish_generation_and_repair(self):
        result = remedy_study.summarize(self.rows)
        self.assertEqual([result[k] for k in ("full", "checked_pass", "grounded_pass", "possible",
                                              "keep", "repair", "fixed", "broken", "rewritten_pass",
                                              "corrected_later", "checked_lost_correction", "correction_lost")],
                         [27, 27, 30, 33, 20, 80, 73, 0, 7, 2, 1, 0])
        self.assertEqual(result["grounded_approved"], 27)
        self.assertEqual(result["grounded_missed"], 11)
        self.assertEqual(result["grounded_wrong"], 0)
