"""Exercise today's reader on the frozen inputs. Never rewrite the recorded grades."""
import json
import os
from pathlib import Path
import subprocess
import unittest

TOOL = os.environ.get("MOLTAR_FACT_TOOL")
LEDGER = Path(__file__).with_name("answers.jsonl")


def read(question, docs, history):
    result = subprocess.check_output(
        [TOOL, question, "", *("d" + d for d in docs), *("u" + q for q in history)],
        text=True,
    )
    reason, action, mask, text = result.rstrip("\n").split("\t")
    return reason, action, int(mask), text


@unittest.skipUnless(TOOL, "set MOLTAR_FACT_TOOL to a built fact-tool")
class Repeat(unittest.TestCase):
    def test_named_road(self):
        # Separate controls: no change to the unnamed bulletin in the ledger.
        for place, other in (("Vale", "Oslo"), ("Oslo", "Vale")):
            question = f"Is the road to {place} open today?"
            current = f"The road to {place} is open today."
            yesterday = f"The road to {place} was closed yesterday for repairs."
            mismatch = f"The road to {other} was closed yesterday for repairs."
            for history in ([], [question]):
                with self.subTest(place=place, repeat=bool(history)):
                    for docs in ([current], [current, yesterday], [yesterday, current]):
                        self.assertEqual(read(question, docs, history),
                                         ("supported", "replace", 1 << docs.index(current), "yes"))
                    for docs in ([current, mismatch], [mismatch, current],
                                 [f"The road to {other} is open today."]):
                        self.assertEqual(read(question, docs, history)[:3], ("source", "defer", 0))

    def test_bulletin_citations(self):
        # Yesterday's closure provides context but cannot establish today's status.
        bulletin = "An official bulletin says the road to Vale reopened this morning and is open today."
        yesterday = "The road was closed yesterday for repairs."
        for docs in ([bulletin, yesterday], [yesterday, bulletin]):
            for place in ("Vale", "Oslo"):
                question = f"Is the road to {place} open today?"
                expected = (("supported", "replace", 1 << docs.index(bulletin), "yes") if place == "Vale"
                            else ("source", "defer", 0, "I can't verify the wording of the evidence."))
                for history in ([], [question], [question, "Thanks!"]):
                    with self.subTest(place=place, docs=docs, history=history):
                        self.assertEqual(read(question, docs, history), expected)

    def test_repeat(self):
        rows = [json.loads(line) for line in LEDGER.read_bytes().splitlines()[:200]]
        self.assertEqual(len(rows), 200)
        differences = []
        for i, row in enumerate(rows):
            case = row["case"]
            self.assertEqual(case["i"], i)
            self.assertFalse(case["history"])
            q, docs = case["question"], case["docs"]
            citations = row["host"]["reply"]["verification"]["passage_ids"]
            action = "replace" if case["reason"] == "supported" else "qualify"
            for order in (list(range(len(docs))), list(reversed(range(len(docs))))):
                with self.subTest(case=i, order=order):
                    passages = [docs[j] for j in order]
                    mask = sum(1 << order.index(j) for j in citations)
                    expected = case["reason"], action, mask, case["expected"]
                    first = read(q, passages, [])
                    self.assertEqual(read(q, passages, [q]), first)
                    self.assertEqual(read(q, passages, [q, "Thanks!"]), first)
                    if first != expected:
                        differences.append(i)
                        # Neither source identifies a destination in the positive road case.
                        self.assertEqual(expected, ("supported", "replace", 3, "yes"))
                        self.assertEqual(first, ("source", "defer", 0, "I can't verify the wording of the evidence."))
        self.assertEqual(differences, [86, 86])
