"""Model-free checks for the natural-completion protocol and published ledger."""
from collections import Counter
import hashlib
import json
import struct
import unittest

import natural as n


class NaturalCompletion(unittest.TestCase):
    def test_design(self):
        rows = n.pairs()
        self.assertEqual(len(rows), 100)
        for i, c in enumerate(rows):
            other = rows[i ^ 1]
            self.assertEqual(c["question"], other["question"])
            self.assertEqual(len(set(c["docs"]) & set(other["docs"])), 1)
            self.assertEqual(c["target"] == other["target"], c["group"] == "irrelevant")
        for j in range(4):
            cells = Counter(list(n.schedule("mixed", i))[j+2][1:] for i in range(100))
            self.assertEqual(sorted(cells.values()), [25]*4)

    def test_long_selection_and_termination(self):
        case = dict(question="Test?", docs=[])
        answer = b"x"*600
        snapshot = struct.pack("<III", 0x4D4F4C54, 3, 1).ljust(160, b"\0")
        snapshot += struct.pack("<III", 5, len(answer), 1)+b"Test?"+answer
        row = dict(ids=[1]*600+[9], ends=list(range(1, 601)), stop=1, passages=[],
                   prompt_hex=b"<|im_start|>user\nTest?".hex(), prompt=[2]*2472,
                   draft_hex=answer.hex(), snapshot=snapshot.hex())
        self.assertEqual(n.raw_case(case, row), answer.decode())
        for edit in (dict(ids=row["ids"][:-1]), dict(stop=0), dict(ends=row["ends"][::-1]),
                     dict(prompt=row["prompt"]+[1]), dict(draft_hex=answer[:-1].hex()),
                     dict(snapshot=snapshot[:-1].hex())):
            with self.assertRaises(AssertionError):
                n.raw_case(case, dict(row, **edit))

    def test_review_binding(self):
        c = n.pairs()[0]
        key, _ = n.sheet_key(c, "One.")
        for answer in ("One. ", "one.", "One.\n"):
            self.assertNotEqual(key, n.sheet_key(c, answer)[0])
        self.assertNotEqual(key, n.sheet_key(n.pairs()[1], "One.")[0])

    def test_deferred_draft_and_withholding(self):
        c = n.pairs()[20]
        self.assertIsNone(n.solve(c["question"], c["docs"]))
        self.assertEqual(n.grounding.resolve(c["question"], c["docs"], "Blue."), ("defer", "Blue."))
        self.assertIsNone(n.wording.review(c["question"], c["docs"], "Blue.")["answer"])

    def test_ledger(self):
        data = (n.HERE/"natural.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "6367232d7d18a718ee2469844cef8930054c1db412baf4c9cee7f8a8933f74fe")
        rows = [json.loads(s) for s in data.splitlines()]
        self.assertEqual(len(rows), 100)
        for c, r in zip(n.pairs(), rows):
            self.assertEqual(c, {k: r[k] for k in c})
            self.assertEqual(sorted(r["passages"]), [0, 1])
            q, docs = r["question"], [r["docs"][i] for i in r["passages"]]
            answers = r["answers"]
            draft = answers["model"]
            self.assertGreater(r["tokens"], 0)
            self.assertEqual(n.grounding.resolve(q, docs, draft), (r["action"], answers["combined"]))
            self.assertEqual(n.solve(q, docs), answers["solver"])
            self.assertEqual(answers["verified"], None if r["action"] == "defer" else answers["combined"])
            extended = n.wording.review(q, docs, draft)
            self.assertEqual(n.wording.review(q, docs)["answer"], answers["wider_solver"])
            self.assertEqual(extended["action"], r["extended_action"])
            self.assertEqual(extended["answer"], answers["wider_verified"])
            self.assertEqual(extended["answer"] or draft, answers["wider_combined"])
            seen = {None: None}
            for k, a in answers.items():
                grade = r["grades"][k]
                self.assertIn(grade, ("S", "C", "C!", "M") if a else (None,))
                self.assertEqual(seen.setdefault(a, grade), grade)

    def test_coverage_and_pair_scores(self):
        rows = [json.loads(s) for s in (n.HERE/"natural.jsonl").read_bytes().splitlines()]
        scores = n.scores(rows)["all"]
        for arm, expected in (
            ("model", (46, 54, 0, 16)),
            ("solver", (12, 0, 88, 6)),
            ("combined", (51, 49, 0, 20)),
            ("wider_solver", (20, 0, 80, 10)),
            ("wider_combined", (55, 45, 0, 22)),
        ):
            self.assertEqual(tuple(scores[arm][k] for k in ("pass_count", "wrong", "withheld", "pairs")), expected)
        for prefix, decision, fallback in (("", "action", {"S": 39, "C": 49}),
                                           ("wider_", "extended_action", {"S": 35, "C": 45})):
            self.assertEqual(scores[prefix+"verified"], scores[prefix+"solver"])
            self.assertEqual(scores[prefix+"combined"]["lost"], 0)
            self.assertEqual(scores[decision]["fallback"], fallback)
            self.assertEqual(scores[decision]["bad_approvals"], 0)


if __name__ == "__main__":
    unittest.main()
