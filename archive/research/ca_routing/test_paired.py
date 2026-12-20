"""Two-tick arithmetic, packet wiring, bare-grid learner and late interference."""

import json
import lzma
import unittest
from collections import Counter
from itertools import product

import paired
import paired_audit as audit
from native import net, sha


def reply(name):
    raw = lzma.decompress((paired.DATA / (name+".xz")).read_bytes())
    return raw.split(b"\n", 2)[2]


class PairedTests(unittest.TestCase):
    def test_plan(self):
        raw = (paired.DATA / "predictions.json").read_bytes()
        self.assertEqual(sha(raw), paired.PLAN)
        standard = paired.weights("pair-00")
        cut = paired.weights("disable-east")
        self.assertEqual([sum(map(abs, standard[i:i+72])) for i in range(0, len(standard), 72)],
                         [12, 16, 15, 15, 28, 8, 16]+[0]*9)
        self.assertEqual([(i, u, v) for i, (u, v) in enumerate(zip(standard, cut)) if u != v],
                         [(2*72+5*9+4, -1, -3)])
        plan = json.loads(raw)
        chain = paired.Chain()
        for name in paired.CASES:
            x = chain.inputs(name)
            predicted, body = paired.predict(name, x)
            self.assertEqual(predicted, {k: v for k, v in plan["frames"][name].items() if k != "kernel"})
            self.assertEqual(body, reply(name))
            chain.accept(name, x, body[-16*net.N:])
        self.assertEqual(chain.score(), plan["score"])

    def test_channels_and_borders(self):
        # Flip one raw output bit. It can reach exactly one input pin,
        # or none for an unused bit or a departure leaving the open plane.
        raw = bytearray(reply("pair-00")[-16*net.N:])
        baseline = paired.wire(raw)
        for k in (0, 119, 120, 1635, 10799):
            for channel, delta, mask in ((2, 1, 4), (3, -120, 8), (4, 0, 16), (0, 0, 0), (1, 0, 0)):
                changed = raw.copy()
                changed[16*k+channel] ^= 1
                expected = bytearray(baseline)
                if not ((channel == 2 and k % 120 == 119) or (channel == 3 and k < 120)):
                    expected[k+delta] ^= mask
                self.assertEqual(paired.wire(changed), expected)
        k = raw[4::16].index(2)
        self.assertFalse(baseline[k] & 16)
        raw[16*k+4] ^= 2
        self.assertEqual(paired.wire(raw), baseline)
        chain = paired.Chain()
        with self.assertRaises(ValueError):
            chain.accept("pair-00", chain.start, raw)

    def test_measured_inputs(self):
        self.assertEqual(audit.archive(), 10)
        trace, counts = audit.measure()
        self.assertEqual((counts["contexts"], counts["departures"], counts["twice_visited"]),
                         (512, 9328, 1241))
        self.assertEqual((counts["input_sites_checked"], counts["changed"], counts["payload_bytes"]),
                         (43200, 433, 12020400))
        scores = audit.score(trace)
        self.assertEqual((scores["intact_writes"], scores["diverted_writes"], scores["frozen_bit_ticks"]),
                         (16, 16, 224))
        self.assertEqual((scores["weighted_unseen"], scores["weighted_errors"], scores["weighted_floor"]),
                         (48, 13, 13))
        self.assertEqual((scores["weighted_forced"], scores["weighted_forced_errors"],
                          scores["weighted_diverted_forced_errors"]), (18, 0, 2))
        # A visit and its restoration on the following tick must fail.
        bad = trace.copy()
        for t in (5, 6):
            b, p = trace[t]
            bad[t] = b, p ^ (1 << (audit.offset(0, 1)+8*120+2))
        with self.assertRaisesRegex(ValueError, "record activity"):
            audit.score(bad)

    def test_drain(self):
        trace, _ = audit.measure()
        outcomes = audit.isolation(trace)
        self.assertEqual(outcomes["dense"], {"drain": 182, "late_records": 52,
                                             "reactivated": 6, "first_reactivation": 34})
        self.assertEqual(outcomes["diagonal_drains"], [93, 92, 94, 92, 92, 93, 93, 93])

    def test_individual_tiles(self):
        # Independently follow individual pulses to the open edges. No traffic
        # from outside may enter during the ten measured ticks.
        trace, _ = audit.measure()
        drains = Counter()
        for i, j in product(range(8), repeat=2):
            base = audit.offset(i, j)
            points = {x+120*y for x, y in product(range(11), repeat=2)}
            b, p = ({k for k in points if field >> (base+k) & 1} for field in trace[0])
            for t in range(15):
                if t < 10:
                    for measured, expected in zip(trace[t], (b, p)):
                        self.assertEqual((measured >> base) & audit.TILE, sum(1 << k for k in expected))
                if t != 2:
                    self.assertTrue(p.isdisjoint({8*120+2, 2*120+8}))
                if not p:
                    drains[t] += 1
                    break
                east = {k+1 for k in p & b}
                north = {k+120 for k in p-b}
                if t < 10:
                    self.assertTrue((east | north) <= points)
                b ^= p
                p = (east | north) & points
        self.assertEqual(drains, {0: 2, 11: 6, 12: 2, 13: 25, 14: 29})


if __name__ == "__main__":
    unittest.main()
