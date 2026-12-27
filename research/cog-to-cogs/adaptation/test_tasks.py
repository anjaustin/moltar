import json
import unittest

import tasks


class Pilot(unittest.TestCase):
    def test_freeze(self):
        self.assertEqual(tasks.manifest(), json.loads((tasks.HERE / "task_manifest.json").read_text()))
        for split in ("in_domain", "out_of_domain", "other"):
            with self.assertRaises(ValueError):
                tasks.load(split)

    def test_paired_prompts(self):
        for split in tasks.SPLITS:
            rows = tasks.generate(split)
            used = set()
            for left, right in zip(rows[::2], rows[1::2]):
                self.assertEqual(sum(a != b for a, b in zip(left["prompt"].split(),
                                                           right["prompt"].split())), 1)
                self.assertEqual(left["change"], left["answer"] != right["answer"])
                keys = {left["key"], right["key"]}
                self.assertTrue(keys.isdisjoint(used))
                used.update(keys)
                for row in (left, right):
                    a, b, c, d = row["fields"]
                    expected = {"balance": a - c + b, "update": c,
                                "schedule": min((c, a), (d, b))[1],
                                "lookup": (c, d)[int(row["reverse"])]}
                    self.assertEqual(row["answer"], str(expected[row["family"]]))

    def test_complete_reply(self):
        row = {"answer": "16"}
        self.assertEqual(tasks.score(row, "16", False), "limit")
        self.assertEqual(tasks.score(row, " \n16 ", True), "correct")
        self.assertEqual(tasks.score(row, "61", True), "wrong")
        for text in ("", "16 or 17", "016", "-16", "16\n16", "16.0", "16<|pad|>", "１６"):
            self.assertEqual(tasks.score(row, text, True), "invalid")
        self.assertTrue(tasks.repeated([1, 2, 3, 2, 3, 2, 3]))
        self.assertFalse(tasks.repeated([1, 2, 3, 2, 3, 2]))
