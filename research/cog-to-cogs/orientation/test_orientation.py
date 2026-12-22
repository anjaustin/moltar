"""Falsification controls for the first-token comparison."""
from itertools import product
import json
import unittest

import study
import audit_bus


class Compare(unittest.TestCase):
    def test_only_relative_direction(self):
        for lower, higher in ((-5, -4), (-1, 1), (2, 3), (0.0, 1e-12)):
            self.assertEqual(study.orient(lower, higher), "MK")
            self.assertEqual(study.orient(higher, lower), "KM")
            self.assertEqual(study.orient(lower + 10, higher + 10), "MK")
        for x in (0, None, float("nan"), float("inf"), -float("inf")):
            self.assertIsNone(study.orient(x, 0))
            self.assertIsNone(study.orient(0, x))

    def test_inverted_agreement(self):
        self.assertEqual(study.outcome(study.agree("KM", "KM")), "reversed")
        self.assertEqual(study.outcome(study.agree("MK", "MK")), "correct")
        for x, y in product(("MK", "KM", None), repeat=2):
            if x != y or x is None:
                self.assertEqual(study.outcome(study.agree(x, y)), "withheld")

    def test_literal_control(self):
        for bits in product((0, 1), repeat=5):
            side, swap, *rest = bits
            docs = study.binding.item("bus", (5, 25)[side], swap, *rest)["docs"]
            routes, first = study.source(docs)
            self.assertEqual(first, "MK"[side])
            self.assertEqual(routes[first], ("Moss", "Knoll")[side ^ swap])
            with self.assertRaises(AssertionError):
                study.source([s.replace("09:05", "09:15").replace("09:25", "09:15") for s in docs])

    def test_constant_winner(self):
        for signs, consensus in (((1, 1), "correct"), ((-1, -1), "reversed"), ((1, -1), "withheld"),
                                 ((0, 0), "withheld"), ((1, 0), "withheld")):
            data = []
            for i, (bits, side, j) in enumerate(product(product("01", repeat=4), (0, 1), (0, 1))):
                data.append(dict(code="".join(bits), side=side, order=study.ORDERS[j], routes={"M": "Moss", "K": "Knoll"},
                                 target="MK"[side], winner=554, index=i, line=i, base="C", ns=i+1, prompt=[0, side, j],
                                 margin=-10 + signs[j] * side, dense=-1 - side, grade="C" if side else "S"))
            pairs, stats = study.analyze(data)
            self.assertEqual(len(pairs), 16)
            self.assertEqual(stats["agreement"]["runtime"], {consensus: 16})
            self.assertEqual(stats["agreement"]["dense"], {"reversed": 16})
            self.assertEqual(stats["passes"], consensus == "correct")
            for key in study.ORDERS:
                self.assertEqual(stats[key]["ids"], 16)
                self.assertEqual(stats[key]["both_ids"], 0)
                self.assertEqual(stats[key]["same"], 16)


class Observations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = list(map(json.loads, (study.HERE / "pairs.jsonl").read_bytes().splitlines()))

    def test_locks(self):
        self.assertEqual(study.p.sha(study.HERE / "pairs.jsonl"),
                         "8c228522f06ab23067d43fc615ce6dc1dcd00b2a5a876ce0d37d0fd4804e5ab3")
        self.assertEqual(study.p.sha(study.HERE / "terms.jsonl"),
                         "1326d937f728e060214d0cbc5943ba7023607fdf44d730b3034c31562487b178")

    def test_sign_and_original_choices(self):
        same, flipped = 0, []
        for i, item in enumerate(self.pairs, 1):
            for order in study.ORDERS:
                obs = item[order]
                same += obs["natural"][0] == obs["natural"][1]
                for mode in ("dense", "runtime"):
                    x, y = obs[mode]["margins"]
                    self.assertEqual(y - x, obs[mode]["change"])
                    self.assertEqual(study.orient(x, y), obs[mode]["labels"])
                    self.assertEqual(audit_bus.directions([y - x]), [obs[mode]["labels"]])
                if obs["dense"]["labels"] != obs["runtime"]["labels"]:
                    flipped.append((i, order))
        self.assertEqual(same, 31)
        self.assertEqual(flipped, [(i, "key_ab" if i in (10, 15) else "key_ba") for i in (2, 7, 8, 10, 13, 14, 15, 16)])

    def test_order_only(self):
        a, b = self.pairs[8], self.pairs[10]
        self.assertEqual((a["code"], b["code"]), ("1000", "1010"))
        for k in study.ORDERS:
            self.assertEqual(a[k]["natural"], "KK")
            self.assertEqual(b[k]["natural"], "KK")
            for mode in ("runtime", "dense"):
                self.assertEqual(a[k][mode]["outcome"], "reversed")
                self.assertEqual(b[k][mode]["outcome"], "correct")

    def test_bad_counts(self):
        root = study.HERE.parents[2] / "build/cog-to-cogs/orientation"
        if not (root / "results.json").is_file():
            self.skipTest("Raw summary absent; run from extracted evidence to test corruption")
        bus = study.p.read(root / "results.json")["bus"]
        audit_bus.recount(self.pairs, bus)
        for k in ("ns", "original", "original_both", "passes", "agreement"):
            with self.assertRaises(AssertionError):
                audit_bus.recount(self.pairs, dict(bus, **{k: {} if k != "agreement" else {"runtime": {}}}))
        for order in study.ORDERS:
            for k in bus[order]:
                bad = dict(bus[order], **{k: None})
                with self.assertRaises(AssertionError):
                    audit_bus.recount(self.pairs, dict(bus, **{order: bad}))
