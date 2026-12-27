"""Offline integrity tests for the second engineering trial."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recount


class TestCoverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.rows = recount.ledgers()

    def test_sealed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in recount.LEDGERS:
                (root/name).write_bytes((HERE/name).read_bytes())
            self.assertEqual(recount.ledgers(root), [self.cases, self.rows])
            for name in recount.LEDGERS:
                original = (HERE/name).read_bytes()
                (root/name).write_bytes(original+b"\n")
                with self.subTest(name=name), self.assertRaises(AssertionError):
                    recount.ledgers(root)
                (root/name).write_bytes(original)

    def test_panel(self):
        with redirect_stdout(io.StringIO()):
            recount.check(self.cases, self.rows)
        for i in range(0, 100, 2):
            a, b = self.cases[i:i+2]
            self.assertEqual(a["family"], b["family"])
            self.assertNotEqual(a["expected"], b["expected"])

    @unittest.skipUnless(os.environ.get("MOLTAR_FACT_TOOL"), "set MOLTAR_FACT_TOOL to a built fact-tool")
    def test_current_reader(self):
        # Use only the evidence packed in the original prompt. Live chat
        # separately checks the rest of the index and omitted user turns.
        for i, case in enumerate(self.cases[:100]):
            host = self.rows[i]["host"]
            reply = host["reply"]
            check = reply["verification"]
            history = reply["history_ids"]
            for order in (reply["passage_ids"], reply["passage_ids"][::-1]):
                with self.subTest(i=i, order=order):
                    args = [os.environ["MOLTAR_FACT_TOOL"], case["question"], host["draft"]]
                    args.extend("d" + case["docs"][j] for j in order)
                    args.extend("u" + case["history"][j][0] for j in history)
                    mask = sum(1 << order.index(j) for j in check["passage_ids"])
                    mask |= sum(1 << (len(order) + history.index(j)) for j in check["history_ids"])
                    result = subprocess.check_output(args, text=True).rstrip("\n").split("\t")
                    self.assertEqual(result, [case["reason"], check["decision"], str(mask), case["expected"]])

    def test_original_and_updated(self):
        for i in range(0, 32, 2):
            prior, change = self.cases[i:i+2]
            person = prior["question"].split()[3]
            self.assertEqual(prior["history"], change["history"][:-1])
            self.assertEqual(prior["history"][i//2][0], f"{person} is staying in the {prior['expected']} cabin.")
            self.assertEqual(change["history"][16][0], f"Update: {person} is staying in the {change['expected']} cabin.")
            for system in ("host", "phone"):
                a, b = (r[system]["reply"] for r in self.rows[i:i+2])
                self.assertEqual(a["passage_ids"], b["passage_ids"])
                self.assertEqual(a["verification"]["history_ids"], [i//2])
                self.assertEqual(b["verification"]["history_ids"], [16])

    def test_rederive_totals(self):
        for i in range(40, 80):
            changed = deepcopy(self.cases[i])
            changed["expected"] += " 0"
            with self.subTest(i=i), self.assertRaises(AssertionError):
                recount.inventory(changed)

    def test_inconsistent_total(self):
        # Changing the answer key cannot make the impossible total feasible.
        case = deepcopy(self.cases[45])
        case["reason"] = "supported"
        case["expected"] = "The Annex has 32 flags in total. The Annex has 5 orange flags."
        with self.assertRaises(AssertionError):
            recount.inventory(case)

    def test_reject_corruption(self):
        for mutation in ("draft", "key", "answer", "rank", "extra", "source", "clock", "token", "snapshot", "wrong approval"):
            i = 101 if mutation == "wrong approval" else 0
            rows = self.rows.copy()
            rows[i] = deepcopy(rows[i])
            row = rows[i]
            p = row["phone"]
            if mutation == "draft":
                p["draft"] += "."
            elif mutation == "key":
                p["key"] = "0"*64
            elif mutation == "answer":
                p["reply"]["response"] = "Fictitious"
            elif mutation == "rank":
                row["rank"][4][0] = row["rank"][0][0]
            elif mutation == "extra":
                row["rank"].pop()
            elif mutation == "source":
                p["reply"]["verification"]["history_ids"] = [2]
            elif mutation == "clock":
                p["native"] = p["complete"]+1
            elif mutation == "token":
                p["ids"].append(7)
            elif mutation == "snapshot":
                p["snapshot"] = "0"*64
            else:
                p["reply"]["verification"]["decision"] = "keep"
            with self.subTest(mutation=mutation), self.assertRaises(AssertionError):
                recount.check(self.cases, rows)

    @unittest.skipUnless((recount.RAW/"review.lock").exists(), "full raw records required")
    def test_full(self):
        self.assertEqual(list(recount.compact()), self.rows)
        with redirect_stdout(io.StringIO()):
            recount.check_text()
            recount.receipts()


if __name__ == "__main__":
    unittest.main()
