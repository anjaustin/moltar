"""No model needed. Run discovery with -s research/cog-to-cogs/bedrock."""
import io
from itertools import product
from pathlib import Path
import struct
import tempfile
import unittest

import binding
import late
import pathstudy
import recount
import residual


class Routing(unittest.TestCase):
    def test_single_path(self):
        for i in range(6):
            y = [(m >> i) & 1 for m in range(64)]
            rows = pathstudy.summarize(y, y)["effects"]
            self.assertEqual([(r["mean"], r["flips"]) for r in rows],
                             [(int(j == i), 32 * int(j == i)) for j in range(6)])
            for row in rows:
                self.assertEqual(row["alone"], row["last"])

    def test_interaction(self):
        y = [float(m == 63) for m in range(64)]
        rows = pathstudy.summarize(y, y)["effects"]
        for row in rows:
            self.assertEqual((row["mean"], row["alone"], row["last"], row["flips"]), (1/6, 0, 1, 1))
        gaps = [((j * 31) ^ (j >> 3)) / 16 - 50 for j in range(64)]
        winners = [int(gap > 0) for gap in gaps]
        effects = pathstudy.summarize(gaps, winners)["effects"]
        self.assertEqual([(r["mean"], r["flips"]) for r in effects], recount.marginal(gaps, winners))

    def test_scalar_rounding(self):
        self.assertEqual(recount.score([[1, 1, 2**24], [1, 1, 1], [-1, 1, 2**24], [1, 1, 2]]), 2)
        with self.assertRaises(AssertionError):
            recount.score([[1, 1.001, 7]] * 4)
        with self.assertRaises(AssertionError):
            pathstudy.audit_projection([dict(fused_diff=1, separate_diff=1)])
        with self.assertRaises(AssertionError):
            pathstudy.f32row(io.BytesIO(struct.pack("<2f", 1, float("nan"))), 2)
        with self.assertRaises(struct.error):
            pathstudy.f32row(io.BytesIO(b"xyz"), 1)

    def test_reject_unverified_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "example"
            file.write_bytes(b"GGUF")
            with self.assertRaises(AssertionError):
                pathstudy.directory(file)


class Binding(unittest.TestCase):
    def test_domains(self):
        rows = binding.cases()
        self.assertEqual(len(rows), 133)
        self.assertEqual(len(set(binding.schedule(rows))), 225)
        for family, expected in (("bus", set(range(60)) - {15}), ("tour", set(range(1, 31)))):
            base = [r for r in rows if r["family"] == family and r["domain"]]
            self.assertEqual(len(base), len(expected))
            self.assertEqual({r["number"] for r in base}, expected)
            self.assertEqual(sum(bool(r["bits"]) for r in base), 2)
            self.assertTrue(all(recount.solve(r["docs"])[0] == r["number"] for r in base))

    def test_factor_meaning(self):
        for family, width in (("tour", 4), ("bus", 5)):
            crossed = {tuple(r["bits"]): r for r in binding.cases() if r["family"] == family and r["bits"]}
            self.assertEqual(set(crossed), set(product(range(2), repeat=width)))
            for bits, r in crossed.items():
                value, first, answer = recount.solve(r["docs"])
                self.assertEqual(value, r["number"])
                self.assertEqual(first, binding.NAMES[family][bits[1] ^ bits[2]])
                for i in range(width):
                    other = bits[:i] + (1 - bits[i],) + bits[i+1:]
                    _, _, alternate = recount.solve(crossed[other]["docs"])
                    self.assertEqual(answer != alternate, i < 2)

    def test_label_is_only_a_reader(self):
        names = binding.NAMES["tour"]
        self.assertIsNone(binding.decision("Welsh and English.", names))
        self.assertIsNone(binding.decision("Welsh. Unknown.", names))
        self.assertEqual(binding.decision("Welsh and English. ENGLISH.", names), "English")
        self.assertEqual(binding.decision("It isn't Welsh.", names), "Welsh")
        c = binding.cases()[0]
        key = binding.sheet_entry(c, "Welsh.")[0]
        self.assertNotEqual(binding.sheet_entry(c, "Welsh. ")[0], key)
        self.assertNotEqual(binding.sheet_entry(dict(c, docs=c["docs"][::-1]), "Welsh.")[0], key)

    def test_extra_claims(self):
        bus = binding.item("bus", 5)
        mark = recount.literal_mark
        self.assertEqual(mark(bus["docs"], bus["question"], "Bus M leaves Moss at 09:05."), "C")
        self.assertEqual(mark(bus["docs"], bus["question"], "The destination of bus K is Moss."), "C")
        self.assertEqual(mark(bus["docs"], bus["question"], "The destination of bus K is Knoll."), "M")
        self.assertEqual(mark(bus["docs"], bus["question"], "The destination of bus M is Moss."), "S")
        dates = binding.item("tour", 15)
        rule = "The tour is in Welsh on even dates and English on odd dates."
        self.assertEqual(mark(dates["docs"], dates["question"], rule), "M")
        self.assertEqual(mark(dates["docs"], "Which language is the tour in on even dates?", rule), "S")
        self.assertEqual(mark(dates["docs"], dates["question"], rule + " Today's tour is in Welsh."), "C")


class Arithmetic(unittest.TestCase):
    def test_binary32(self):
        x = [float(2 ** 24)] * 1024
        self.assertEqual(recount.plus(x, [1] * 1024), tuple(x))
        self.assertEqual(residual.normalized([0] * 1024, x, 1)[0], [0] * 1024)
        self.assertEqual(late.score([0] * 1024, x, [1] * 4), 0)
        self.assertEqual(late.score([127] * 1024, [1] * 1024, [1] * 4), 127 * 1024)

    def test_late_interaction(self):
        rows = [dict(winner=int(m == 7), margin=float(m == 7)) for m in range(8)]
        for effect in late.effects(rows):
            self.assertEqual((effect["flips"], effect["mean"]), (1, 1/3))

    def test_sealed_winners(self):
        obs = Path(__file__).with_name("observed")
        cases = recount.load(obs / "routes.json")["pairs"]
        for i in range(64):
            self.assertEqual(cases["destination"]["ids"][i], 41749 if i & 48 else 8459)
            self.assertEqual(cases["minute"]["ids"][i], 8459)
            self.assertEqual(cases["day_final"]["ids"][i], 31077)
        first = recount.load(obs / "residual.json")["rows"]
        second = recount.load(obs / "late.json")
        seen = set()
        for row, post in zip(first, second):
            if row["prefix"] == "list00" and not row["exchange"]:
                self.assertTrue(all(r["winner"] == 31077 for r in row["omit"]))
                self.assertEqual([m["winner"] for m in post["masks"]], [3979] * 7 + [31077])
                seen.add(row["condition"])
        self.assertEqual(seen, {0, 1})


if __name__ == "__main__":
    unittest.main()
