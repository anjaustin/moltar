"""Model-free controls for the sealed evidence-dependence experiment."""
from collections import Counter
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import dependence as d
import isolation
import manifold as m


class Manifold(unittest.TestCase):
    def test_prior_partition(self):
        rows = [r for r in map(json.loads, (m.HERE/"natural.jsonl").read_bytes().splitlines())
                if r["action"] == "defer"]
        total = Counter()
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["question"], b["question"])
            fixed = a["target"] == b["target"]
            if fixed:
                self.assertEqual(a["passages"], b["passages"])
            same = a["answers"]["model"] == b["answers"]["model"]
            passes = sum(r["grades"]["model"] == "S" for r in (a, b))
            total[fixed, same, passes] += 1
        self.assertEqual(total, {(True, True, 2): 6, (True, False, 0): 4,
                                 (False, True, 0): 4, (False, True, 1): 4,
                                 (False, False, 0): 11, (False, False, 1): 7, (False, False, 2): 8})

    def test_retrospective_word_checks(self):
        # This earlier series has no reversal, removal or token probability
        # measurements. Exercise just the two word checks on its sealed text.
        copied, sourced = Counter(), Counter()
        for r in map(json.loads, (m.HERE/"natural.jsonl").read_bytes().splitlines()):
            if r["action"] != "defer":
                continue
            query = d.terms(r["question"])
            docs = [d.terms(s) for s in r["docs"]]
            novel = d.terms(r["answers"]["model"]) - query
            grade = r["grades"]["model"]
            if novel and novel <= docs[0] | docs[1]:
                copied[grade] += 1
            for a,b in (docs, docs[::-1]):
                if query and query <= a and not query <= b and novel <= a and novel-b:
                    sourced[grade] += 1
        self.assertEqual(copied, {"S":20, "C":16})
        self.assertEqual(sourced, {"S":2})

    def test_block_design(self):
        cases = m.cases()
        self.assertEqual(m.sha(m.HERE/"manifold_blocks.jsonl"),
                         "dd62af99e169fed333287b15f695dc3f6374a02e63f6d895bfb29a4b853f728f")
        self.assertEqual(len({r["question"] for r in cases}), 30)
        self.assertEqual(Counter(m.schedule(i)["rotation"] for i in range(120)), dict.fromkeys(range(4), 30))
        for start in range(0, 120, 4):
            a, b, c, u = cases[start:start+4]
            self.assertEqual(a["target"], b["target"])
            self.assertNotEqual(a["target"], c["target"])
            self.assertEqual(len({r["question"] for r in (a, b, c, u)}), 1)
            self.assertEqual(set(a["docs"]), (set(a["docs"]) & set(b["docs"])) |
                             (set(a["docs"]) & set(c["docs"])))
            self.assertFalse(set(b["docs"]) & set(c["docs"]))
            self.assertIn(u["state"], ("missing", "conflict"))

    def test_copy_and_direction(self):
        q = "Who runs the mill?"
        docs = ["Paz runs the mill.", "Uma runs the farm."]
        full = "Paz."
        def decide(**kwargs):
            return d.decide(**dict(dict(question=q, ranked=docs, draft=full, reversed_draft=full,
                                       singles=[full, "Uma."], probabilities=[.75, .5]), **kwargs))
        self.assertTrue(all(decide().values()))
        self.assertFalse(decide(probabilities=[.91, .499])["primary_probability"])
        self.assertTrue(decide(probabilities=[.1])["primary"])
        self.assertFalse(decide(singles=[full, full])["dependence"])
        self.assertFalse(decide(singles=["Uma.", full])["aligned"])
        self.assertFalse(decide(reversed_draft="Paz")["primary"])
        self.assertTrue(decide(ranked=docs[::-1], singles=["Uma.", full])["primary"])
        self.assertFalse(decide(ranked=docs[::-1], singles=["Uma.", full])["first_only"])
        self.assertFalse(decide(ranked=[docs[0], "Uma runs the mill."])["source"])
        self.assertFalse(decide(draft="The mill.")["copy"])
        self.assertFalse(decide(draft="Paz at 14:00.")["copy"])
        self.assertTrue(decide(draft="Uma.")["copy"])
        self.assertFalse(decide(draft="Uma.")["source"])
        self.assertEqual(d.terms("It is not 14:30 or 42.5."), {"not", "14:30", "42.5"})

    def test_trace_rejects_drift(self):
        c = m.cases()[0]
        q = c["question"].encode()
        snapshot = struct.pack("<III", 0x4D4F4C54, 3, 1).ljust(160, b"\0")
        snapshot += struct.pack("<III", len(q), 2, 1) + q + "é".encode()
        trace = []
        for j, ids in enumerate(([0, 1], [1, 0], [0], [1])):
            p = "\nContext:\n" + "".join(c["docs"][i]+"\n" for i in ids) + "\nQuestion: " + c["question"]
            for scan in (0, 1):
                r = dict(view=j, passages=ids, prompt=list(p.encode()), prompt_hex=p.encode().hex(), stop=1,
                         inspect=scan, scan_ns=scan, native_ns=5, ids=[4, 5, 7], pieces=["c3", "a9"],
                         probabilities=[.6, .9, .1] if scan else [], draft_hex="c3a9")
                if not j:
                    r["snapshot"] = snapshot.hex()
                trace.append(r)
        raw = dict(trace[0], ends=[1, 2])
        args, times = m.validate_trace(c, trace, raw)
        self.assertEqual((args[2], args[-1], times["extra"]), ("é", [.6, .9], 15))
        for j, field, bad in ((3, "probabilities", [.8, float("nan"), .3]), (0, "ids", [7, 5, 7]),
                              (2, "prompt", [1]), (4, "stop", 0), (1, "snapshot", ""),
                              (5, "pieces", ["c3", "aa"]), (6, "passages", [0])):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                altered = copy.deepcopy(trace)
                altered[j][field] = bad
                m.validate_trace(c, altered, raw)
        # Even if both probes agree, a scratch turn may not have saved a session.
        for r in trace[6:]:
            r["snapshot"] = snapshot.hex()
        with self.assertRaises(AssertionError):
            m.validate_trace(c, trace, raw)

    def test_screening_criteria(self):
        flags = d.decide("Which hill?", ["Hill 1.", "Plain 2."], "1", "1", ["1", "2"], [.7])
        ledger = [dict(r, signals=dict(flags), grade="S", tokens=1, mean_log=-1, minimum=.7,
                       draft="1", passages=[0, 1]) for r in m.cases()]
        for r in ledger[60:]:
            r["signals"]["primary"] = False
        self.assertTrue(m.score(ledger)["advance"])
        ledger[59]["signals"]["primary"] = False
        self.assertFalse(m.score(ledger)["advance"])
        ledger[59]["signals"]["primary"] = True
        for grade in ("M", "C", "C!"):
            ledger[0]["grade"] = grade
            self.assertFalse(m.score(ledger)["advance"])
        ledger[0]["grade"] = "S"
        for r in ledger:
            r["signals"]["primary"] = bool(r["i"] % 2)
        self.assertFalse(m.score(ledger)["advance"])

    def test_isolation_contrasts(self):
        rows = []
        for c in m.cases():
            r = {n:c[n] for n in ("i", "group", "state")}
            r["keys"] = dict(ranked=1, reversed=2)
            if r["group"] != "compose" and r["state"] in m.STATES[:3]:
                r.update(support_rank=1, match="neither")
                r["keys"].update(first=2, last=1, only=2)
            rows.append(r)
        result = isolation.analyze(rows, {1:"C", 2:"S"})
        self.assertEqual(result["reversal"]["ranked_to_reversed"], {"fail_pass":120})
        self.assertEqual(result["single"]["first_to_last"], {"pass_fail":72})
        self.assertEqual(result["single"]["only"]["triples"], 24)
        self.assertNotIn("only", result["groups"]["compose"])
        self.assertNotIn("only", result["uncertain"]["conflict"])

    def test_reuse_identical_judgments_only(self):
        c = m.cases()[0]
        key, entry = m.natural.sheet_key(c, "Orla.")
        self.assertNotEqual(key, m.natural.sheet_key(c, "Orla. ")[0])
        self.assertNotEqual(key, m.natural.sheet_key(m.cases()[1], "Orla.")[0])
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            out = Path(d)
            (out/"reviews").mkdir()
            m.save(out/"freeze.json", {"protocol":"test"})
            sheet = [{key:entry}]
            self.assertIsNone(m.reviews(out, sheet))
            file = out/"reviews/1.json"
            file.write_text(json.dumps({key:dict(entry, marks="S")}))
            self.assertEqual(m.reviews(out, sheet, True), {key:"S"})
            self.assertEqual(m.reviews(out, sheet, True), {key:"S"})
            file.write_text(json.dumps({key:dict(entry, marks="C")}))
            with self.assertRaises(AssertionError):
                m.reviews(out, sheet)

    def test_primary_rejection(self):
        p = m.HERE/"manifold.jsonl"
        self.assertEqual(m.sha(p),"ad6650a1cfdf0c74e6f258edcf5f6581c5bd26e0143c6b58f71634e2ed000636")
        rows = list(map(json.loads,p.read_bytes().splitlines()))
        for c,r in zip(m.cases(),rows):
            self.assertEqual(c,{k:r[k] for k in c})
            args = (r["question"],[r["docs"][i] for i in r["passages"]],r["draft"],r["reverse"],
                    r["singles"],[r["minimum"]])
            self.assertEqual(d.decide(*args),r["signals"])
            self.assertEqual(m.natural.sheet_key(c,r["draft"])[0],r["key"])
        report = m.score(rows)
        self.assertFalse(report["advance"])
        self.assertEqual([r["i"] for r in rows if r["signals"]["primary"]],[0,1,34,43])
        self.assertEqual((rows[40]["draft"],rows[40]["grade"]),(rows[43]["draft"],"S"))
        self.assertEqual(rows[43]["grade"],"C")
        self.assertTrue(rows[43]["signals"]["primary_probability"])
        self.assertEqual(report["all"]["primary"]["lost"],58)
        self.assertEqual(report["all"]["deliver"]["correct"],61)


if __name__ == "__main__":
    unittest.main()
