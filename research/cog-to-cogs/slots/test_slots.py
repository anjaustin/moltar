"""Synthetic controls: two-source examples alone can fit opposite accounts."""
from collections import Counter
from itertools import permutations, product
import json
import unittest

import run


class AlternativeRules(unittest.TestCase):
    def score(self, choose):
        rows = []
        for bits, odd, (x, y) in product(product(range(2), repeat=4), (0, 1), permutations(run.NAMES, 2)):
            winner = choose(x, y, bits)
            rows.append(dict(x=x, y=y, odd=odd, bits=bits, winner=winner,
                             scores={k: float(k == winner) for k in run.NAMES},
                             control=0 if {x, y} == set(run.VALID) else None))
        return run.summarize(rows)

    def test_only_two_names(self):
        first = self.score(lambda x, y, b: x)
        avoid = self.score(lambda x, y, b: "English" if y == "Welsh" else "Welsh")
        self.assertEqual(first["old"], avoid["old"])
        for where in ("retained_first", "retained_second"):
            for word in ("French", "German"):
                self.assertEqual(first["x_" + word][where]["inserted"], 32)
                self.assertEqual(avoid["x_" + word][where]["inserted"], 0)
        self.assertEqual(first["neither"]["first"], 64)
        self.assertEqual(avoid["neither"]["first"], 0)

    def test_source_only(self):
        data = self.score(lambda x, y, b: run.VALID[b[1] ^ b[2]])
        self.assertEqual((data["assignment"], data["listing"]), (192, 192))
        self.assertEqual((data["date"], data["passages"], data["prior_parity"]), (0, 0, 0))

    def test_out_of_set(self):
        data = self.score(lambda x, y, b: "stop")
        self.assertEqual(data["neither"]["winners"], {"stop": 64})
        self.assertEqual(data["x_German"]["retained_first"]["gap_up"], 0)
        self.assertEqual(data["y_French"]["retained_second"]["original"], 0)


class SealedResults(unittest.TestCase):
    def test_conditional_winners(self):
        ledger = run.HERE / "slots.jsonl"
        self.assertEqual(run.p.sha(ledger), "df21555141fe3b3f3f3544e5f5c0e46c27c18a44315f1632b39fe1eeacb34266")
        rows = list(map(json.loads, ledger.read_bytes().splitlines()))
        prior = list(map(json.loads, (run.HERE.parent / "bedrock/observed/binding.jsonl").read_bytes().splitlines()))
        seen = {}
        counts = Counter()
        for row in rows:
            old = prior[row["case"]]
            first = old["listed"]
            self.assertIn(row["winner"], run.VALID)
            kind = (row["x"] in run.VALID, row["y"] in run.VALID)
            counts[kind, row["winner"] == first] += 1
            if all(kind):
                self.assertEqual(row["winner"], row["x"])
            else:
                self.assertFalse(any(word in old["answer"] for word in ("French", "German")))
            seen[tuple(row["bits"] + [row["odd"], row["x"], row["y"]])] = row["winner"]
        self.assertEqual(len(seen), 384)
        self.assertEqual(counts, {((True, True), True): 32, ((True, True), False): 32,
                                  ((False, False), True): 64, ((False, True), True): 128,
                                  ((True, False), True): 117, ((True, False), False): 11})
        comparisons = [key for key in seen if key[0] == 0 and seen[key] != seen[(1,) + key[1:]]]
        self.assertEqual(comparisons, [(0, 1, 1, 0, 1, "English", "French")])

    def test_single_changes(self):
        rows = list(map(json.loads, (run.HERE / "slots.jsonl").read_bytes().splitlines()))
        data = run.summarize(rows)
        for slot in ("x", "y"):
            for language in ("French", "German"):
                parts = data[slot + "_" + language].values()
                self.assertEqual(sum(c["up"] for c in parts), 64)
                self.assertEqual(sum(c["gap_up"] for c in parts), 64)
                self.assertEqual(sum(c["inserted"] for c in parts), 0)
        self.assertEqual(data["assignment"], 149)
        self.assertEqual(data["listing"], 149)
        self.assertEqual(data["prior_parity"], 9)
        self.assertEqual(data["passages"], 7)
