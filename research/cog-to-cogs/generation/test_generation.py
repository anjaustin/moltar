"""Direct checks of the gate, arithmetic, distributions, failure cases and real scores."""
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import struct
import sys
import unittest
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import language as lm
import scores
from pulse import Circuit, bits, number, ones, planes, unpack


def export(name, result):
    data = (json.dumps(result, sort_keys=True, indent=2)+"\n").encode()
    return data == (HERE/name).read_bytes()


class PulseTests(unittest.TestCase):
    def test_sources(self):
        for line in (HERE/"inputs.sha256").read_text().splitlines():
            expected, name = line.split()
            self.assertEqual(sha256((HERE/name).read_bytes()).hexdigest(), expected, name)

    def test_both_times_on_a_switch_pair(self):
        c = Circuit(2)
        c.outputs = c.AND(2, 3), c.XOR(2, 3), c.NOT(2)
        for a, b in product(range(2), repeat=2):
            self.assertEqual(c.literal((a, b)), (int(a and b), int(a != b), 1-a))

    def test_all_five_bit_sums_and_comparisons(self):
        c = Circuit(10)
        a, b = c.pins[:5], c.pins[5:]
        c.outputs = c.add(a, b) + (c.greater(a, b), c.greater(a, b, tie=1))
        pairs = list(product(range(32), repeat=2))
        pins = sum((planes(col, 5) for col in zip(*pairs)), ())
        values = unpack(c.run(pins, ones(len(pairs))), len(pairs))
        for (x, y), v in zip(pairs, values):
            self.assertEqual((v & 31, bool(v & 32), bool(v & 64)),
                             ((x+y) % 32, x > y, x >= y))

    def test_finite_float_control(self):
        c = scores.comparator()
        raw = (0, 0x80000000, 1, 0x80000001, 0x3f800000, 0x3f800001,
               0xbf800000, 0xbf800001, 0x7f7fffff, 0xff7fffff)

        def real(x):
            return struct.unpack("<f", struct.pack("<I", x))[0]

        for a, b in product(raw, repeat=2):
            left, right = bits(a, 32)+bits(0, 16), bits(b, 32)+bits(65535, 16)
            result = c.run(left + right)
            self.assertEqual(result, right if real(b) > real(a) else left)
        for a, b in ((0x80000000, 0), (0xbf800001, 0xbf800000), (1, 0x80000001)):
            out = c.literal(bits(a, 32)+bits(1, 16)+bits(b, 32)+bits(2, 16))
            self.assertEqual(number(out[32:]), 2 if real(b) > real(a) else 1)

    def test_constructed_tie_requires_refinement(self):
        c = scores.comparator()
        raw = bytearray(4*scores.N)
        struct.pack_into("<I", raw, 4*3, 0x3f800000)
        struct.pack_into("<I", raw, 4*65535, 0x3f800001)
        coarse = bytearray(raw)
        coarse[0::4] = coarse[1::4] = bytes(scores.N)
        self.assertEqual(scores.tournament(c, raw)[0], 65535)
        self.assertEqual(scores.tournament(c, coarse)[0], 3)
        self.assertEqual(scores.refine(c, raw, [3, 65535]), 65535)


class LanguageTests(unittest.TestCase):
    def test_all_renamings(self):
        data = json.loads((HERE/"language.json").read_bytes())
        required = Counter()
        for red, blue, *_ in permutations(range(1, 7)):
            # A bit works exactly when it separates the two colors.
            difference = red ^ blue
            required[str(difference & -difference)] += 2  # either assignment
        short, gap = data["short"], data["gap"]
        self.assertEqual(required, short["selected"]["masks"])
        for label, n in (("last", 0), ("low_bit", required["1"]), ("selected", 1440)):
            for panel, expected in ((short, n), (gap, 0)):
                r = panel[label]
                self.assertEqual(r["exact_distributions"], expected)
                self.assertEqual(r["greedy_pairs"], expected)
                self.assertEqual(r["greedy_supported"], 1440+expected)
                self.assertEqual(r["same_parameters_on_verb_swap"], (1440-expected)//2)

    def test_unreachable_previous_word(self):
        for mask in lm.MASKS:
            a, b = (lm.encode(lm.WORDS, lm.corpus(r, True)) for r in (False, True))
            self.assertNotEqual(a, b)
            self.assertEqual(lm.reference(a, mask)[0], lm.reference(b, mask)[0])

    def test_reject_cycle_and_missing_context(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            lm.generate({7:(1, 1), 1:(1, None)}, lm.WORDS)
        with self.assertRaisesRegex(ValueError, "unseen"):
            lm.generate({7:(None, 1)}, lm.WORDS)

    def test_sampler_rejects_unequal_binary_weights(self):
        examples = lm.encode(lm.WORDS, ("red", "red", "blue"))
        bank, refs = lm.train(lm.update(), [examples], (0,))
        with self.assertRaisesRegex(ValueError, "one fair bit"):
            lm.transition_table(lm.decoder(), bank, (0,), refs)

    def test_language_export(self):
        self.assertTrue(export("language.json", lm.analyze()))


@unittest.skipUnless(scores.DEFAULT.exists(), "requires the historical bedrock archive")
class ArchiveTests(unittest.TestCase):
    def test_archive_export(self):
        self.assertTrue(export("scores.json", scores.analyze(scores.DEFAULT)))

    def test_recorded_wrong_answer(self):
        root = "moltar-bedrock/build/cog-to-cogs/bedrock/"
        with ZipFile(scores.DEFAULT) as z:
            source = z.read(root + "freeze.json")
            case = z.read(root + "binding/88.json")
            meta = json.loads(z.read(root + "binding/freeze.json"))
            raw = z.read(root + "binding/logits.f32")
        self.assertEqual(sha256(source).hexdigest(),
                         "b73f436822b9cca525673884544a7fe5f24c8e6afff21fe9036abc2001d6fc0d")
        self.assertEqual(sha256(case).hexdigest(),
                         "13be950d42a0eec5a2fa6efec20d40025f200ebe534ee39c68d438eb30bf1a98")
        self.assertEqual(meta["order"][138], [88, "bus"])
        row = next(item for item in json.loads(case) if item["inspect"])
        self.assertEqual((len(row["prompt"]), row["ids"][-4:]), (116, [8459, 1255, 523, 7]))
        self.assertEqual(bytes.fromhex("".join(row["pieces"])).decode(),
                         "The destination of the bus leaving first is Knoll.")
        self.assertEqual(bytes.fromhex(row["snapshot"])[-len(bytes.fromhex(row["draft_hex"])):],
                         bytes.fromhex(row["draft_hex"]))
        values = struct.unpack_from("<65536f", raw, 138*65536*4)
        self.assertEqual(sorted(range(65536), key=values.__getitem__, reverse=True)[:2],
                         [8459, 41749])
        self.assertEqual(values[8459]-values[41749], 0.12270450592041016)


if __name__ == "__main__":
    unittest.main()
