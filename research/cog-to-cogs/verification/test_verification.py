"""Model-free integrity and regression checks for the frozen engineering trial.

These checks preserve the trial-1 bytes; test_reader.py separately calls the
current C reader when MOLTAR_FACT_TOOL is supplied.
"""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit
import panel
import score


class TestPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = audit.ledger("cases.jsonl")
        cls.rows = audit.ledger("answers.jsonl")

    def test_frozen_panel(self):
        self.assertEqual(self.cases, json.loads(json.dumps(panel.panel())))
        self.assertEqual(len(self.cases), 116)
        self.assertEqual(len({(x["question"], tuple(x["docs"]), str(x["history"])) for x in self.cases}), 116)
        with redirect_stdout(io.StringIO()):
            audit.audit(self.rows)

    def test_reversed_labels(self):
        for platform in (0, 1):
            ordinary, reversed_case = self.rows[platform:4:2]
            self.assertEqual(self.cases[0]["docs"][0].replace("correct.", "reversed."), self.cases[1]["docs"][0])
            self.assertEqual(ordinary["delivered"], "The destination of the bus leaving first is Dale.")
            self.assertEqual(reversed_case["delivered"], "The destination of the bus leaving first is Cove.")
            self.assertEqual(set(reversed_case["check"]["passage_ids"]), {0, 1})

    def test_coverage_guard(self):
        for row in self.rows[224:228]:
            self.assertEqual(len(self.cases[row["i"]]["docs"]), 6)
            self.assertEqual(len(row["passages"]), 5)
            self.assertEqual(row["check"]["reason"], "incomplete")
            self.assertEqual(row["check"]["decision"], "defer")
            self.assertIn(row["reader"]["reason"], ("supported", "conflict"))

    def test_source_ids(self):
        # Expected input positions in the panel, before retrieval reorders
        # them. Account for the non-answering side of a conflict as well.
        for row in self.rows:
            i, check = row["i"], row["check"]
            family = self.cases[i]["family"]
            history = []
            if family in ("clock", "choice", "tie", "uncertain", "office"):
                docs = [1]
            elif family in ("polarity", "mass", "conflict") or i == 35:
                docs = [0]
            elif family == "memory":
                docs = [1] if i in (96, 97) else []
                history = [1] if i in (90, 91, 94, 95) else [0]
            elif family == "fee":
                docs = {67: [0, 1], 69: []}.get(i, [1])
            elif family == "transfer":
                docs = []
            else:
                docs = [0, 1]
            with self.subTest(i=i, platform=row["platform"]):
                self.assertEqual(sorted(check["passage_ids"]), docs)
                self.assertEqual(check["history_ids"], history)
                self.assertEqual(check["passage_ids"], [j for j in row["passages"] if j in docs])

    def test_answer_corruption(self):
        for key, value in (("draft", "Wrong."), ("i", 4), ("grade", "?"), ("selections", [7, 7]),
                           ("passages", []), ("history", [91]), ("key", "00"*32)):
            rows = [dict(self.rows[0], **{key: value}), *self.rows[1:]]
            with self.subTest(key=key), self.assertRaises(AssertionError), redirect_stdout(io.StringIO()):
                audit.audit(rows)


@unittest.skipUnless((audit.RAW/"review.lock").is_file(), "full local trace required")
class TestTrace(unittest.TestCase):
    def test_replay(self):
        self.assertEqual(list(audit.compact(audit.RAW)), audit.ledger("answers.jsonl"))

    def test_reject_edited_trace(self):
        case = audit.ledger("cases.jsonl")[1]
        data = {k: audit.read(audit.RAW/f"host/1-{k}.json") for k in score.r.arms(1, False)}
        score.validate(case, data, False)
        for mutation in ("early", "done", "prompt", "token", "persist", "source", "clock", "release", "off"):
            rows = deepcopy(data)
            row = rows["stream"]
            if mutation == "early":
                row["events"].insert(0, {"type": "delta", "text": "Wrong."})
            elif mutation == "done":
                row["events"][-1]["result"]["response"] = "Wrong."
            elif mutation == "prompt":
                row["trace"]["prompt"][1] += 1
            elif mutation == "token":
                row["trace"]["ids"][-1] = 6
            elif mutation == "persist":
                row["snapshot"] = row["snapshot"][:-2]
            elif mutation == "source":
                row["reply"]["verification"]["passage_ids"].append(999)
            elif mutation == "clock":
                row["trace"]["native_ns"] = row["complete_ns"]+1
            elif mutation == "release":
                rows["cli"]["stdout"] += " Surprise."
            else:
                rows["off"]["reply"]["verification"] = {}
            with self.subTest(mutation=mutation), self.assertRaises(AssertionError):
                score.validate(case, rows, False)


if __name__ == "__main__":
    unittest.main()
