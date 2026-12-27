"""Check the current C reader against the frozen trial-1 panel.

Set MOLTAR_FACT_TOOL to a freshly built fact-tool.  The archived
answers.jsonl keeps the trial-1 reader's decisions unchanged; this test
records the decisions of the current reader separately.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import unittest

HERE = Path(__file__).resolve().parent
TOOL = os.environ.get("MOLTAR_FACT_TOOL")


def ledger(name):
    return [json.loads(line) for line in (HERE / name).read_bytes().splitlines()]


def read(question, docs, users, draft=""):
    raw = sp.check_output(
        [TOOL, question, draft, *("d" + d for d in docs), *("u" + q for q, _ in users)],
        text=True,
    )
    reason, decision, mask, answer = raw.rstrip("\n").split("\t")
    assert 0 <= int(mask) < 1 << (len(docs) + len(users))
    return reason, decision, int(mask), answer


# The 16 transfer challenges were declined by the trial-1 reader.  Later
# reader revisions absorbed most of those forms.  These are the current
# decisions in both document orders; update them only with the reader.
TRANSFER = {
    100: ("supported", "replace", "Coach A sets out earliest."),
    101: ("supported", "replace", "Bus M leaves first."),
    102: ("supported", "replace", "Bus R leaves at 08:55."),
    103: ("supported", "replace", "Bus H leaves last."),
    104: ("supported", "replace", "Bus R leaves first."),
    105: ("supported", "replace", "The Office has 7 pens in total."),
    106: ("supported", "replace", "The Hall has 10 windows in total."),
    107: ("supported", "replace", "The top sample weighs 125.5 grams."),
    108: ("source", "defer", "I can't verify the wording of the evidence."),
    109: ("supported", "replace", "Uma is staying in the Green Hill cabin."),
    110: ("source", "defer", "I can't verify the wording of the evidence."),
    111: ("source", "defer", "I can't verify the wording of the evidence."),
    112: ("conflict", "qualify", "The sources conflict. I can't establish a single answer."),
    113: ("supported", "replace", "Lea is staying in the Iris cabin."),
    114: ("supported", "replace", "Bus Q leaves at 14:17 with a fare of $3."),
    115: ("missing", "qualify", "I need more information to answer this question."),
}


@unittest.skipUnless(TOOL, "set MOLTAR_FACT_TOOL to a built fact-tool")
class TestCurrentReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = ledger("cases.jsonl")
        cls.answers = ledger("answers.jsonl")

    def test_positive_panel(self):
        for i, case in enumerate(self.cases[:100]):
            row = self.answers[2 * i]
            check, history = row["check"], row["history"]
            users = [case["history"][j] for j in history]
            for order in (row["passages"], row["passages"][::-1]):
                with self.subTest(i=i, order=order):
                    docs = [case["docs"][j] for j in order]
                    mask = sum(1 << order.index(j) for j in check["passage_ids"])
                    mask |= sum(1 << (len(order) + history.index(j)) for j in check["history_ids"])
                    result = read(case["question"], docs, users, row["draft"])
                    self.assertEqual(result, (case["reason"], check["decision"], mask, case["expected"]))
                    # The standalone trial also supplied superseded cabin
                    # assignments that recall excluded from the live prompt.
                    if users != case["history"]:
                        reader = row["reader"]
                        self.assertEqual(read(case["question"], docs, case["history"]),
                                         (reader["reason"], reader["decision"], reader["mask"], reader["text"]))

    def test_transfer_panel(self):
        self.assertEqual(sorted(TRANSFER), list(range(100, 116)))
        for i in range(100, 116):
            case = self.cases[i]
            for docs in (case["docs"], case["docs"][::-1]):
                with self.subTest(i=i, reversed=docs != case["docs"]):
                    reason, decision, _, answer = read(case["question"], docs, case["history"])
                    self.assertEqual((reason, decision, answer), TRANSFER[i])


if __name__ == "__main__":
    unittest.main()
