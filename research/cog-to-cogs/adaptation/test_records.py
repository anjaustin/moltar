from collections import Counter
from copy import deepcopy
import json
import unittest

import recount
import tasks


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.outputs, cls.arms, cls.logs = recount.load()
        cls.meta = json.loads((recount.RECORDS / "model_manifest.json").read_bytes())

    def test_paired_result(self):
        frozen = self.outputs["frozen-1"]
        self.assertEqual(recount.metrics(self.rows, frozen["recommended"])["correct"], 19)
        self.assertEqual(recount.metrics(self.rows, frozen["greedy"])["correct"], 20)
        for seed in recount.SEEDS:
            primary = self.outputs[f"tiny-{seed}"]
            self.assertEqual(primary["greedy"], frozen["greedy"])
            self.assertEqual(recount.metrics(self.rows, primary["recommended"])["changed"], 5)
        self.assertEqual(recount.comparison(self.rows, self.outputs, "tiny", "recommended"),
                         (4.167, 0.0, 10.417))
        for modes in self.outputs.values():
            for block in modes.values():
                self.assertEqual(recount.metrics(self.rows, block)["balance"], 0)

    def test_training_signal(self):
        train = tasks.load("train")
        hits, varied, nonzero = Counter(), Counter(), 0
        for log in self.logs.values():
            for step in log:
                nonzero += step["gradient_norm"] > 0
                for i in range(0, 16, 4):
                    group = step["draws"][i:i+4]
                    family = train[group[0]["i"]]["family"]
                    n = sum(x["grade"] == "correct" for x in group)
                    hits[family] += n
                    varied[family] += 0 < n < 4
        self.assertEqual(hits, {"balance": 71, "update": 2304})
        self.assertEqual(varied, {"balance": 58, "update": 0})
        self.assertEqual(nonzero, 55)

    def test_reject_altered_draws(self):
        sample = self.outputs["frozen-1"]["recommended"][0]
        for edit in ({"grade": "correct"}, {"text": self.rows[0]["answer"]},
                     {"ids": sample["ids"][:-1]}, {"i": 1}, {"repeated": True}):
            with self.subTest(edit=edit), self.assertRaises(AssertionError):
                recount.validate(self.rows[0], dict(sample, **edit), self.meta["pieces"], 8)

    def test_reject_altered_training(self):
        logs = deepcopy(self.logs)
        logs["tiny-41"][0]["hits"] += 1
        with self.assertRaises(AssertionError):
            recount.training(self.meta, self.arms, logs)
        configs = deepcopy(self.arms)
        configs["tiny-41"]["config"]["groups"]["0"].pop()
        with self.assertRaises(AssertionError):
            recount.training(self.meta, configs, self.logs)
