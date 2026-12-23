"""Offline checks for deterministic Deep Sea. No benchmark dependencies."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from certify import networks, or_table, small
from evidence import RECORD, select
from recount import SIZES, generate, inventory, verify
from shoal import Fabric, Layout, MODES, pins
from transfer import audit


class CircuitTests(unittest.TestCase):
    def test_archive_interpreter(self):
        self.assertEqual(or_table(), 8)
        self.assertEqual(networks(), 2040)

    def test_site_and_wire_budget(self):
        for n in (10, 50):
            for mode in MODES:
                layout = Layout(n, mode)
                self.assertEqual(layout.inventory(), inventory(n, mode))
                self.assertLessEqual(layout.ticks, 50)
                self.assertEqual(layout.links, layout.frame(n*n-1, 7).check().links)
                if mode == "linked":
                    slots = sum(u-t for t, _, u, _ in layout.links)
                    peak = max(sum(t <= k < u for t, _, u, _ in layout.links)
                               for k in range(layout.ticks))
                    self.assertEqual((slots, peak), {10: (2811, 402), 50: (77755, 10002)}[n])
            self.assertEqual(Layout(n, "linked").links, Layout(n, "swapped").links)
        for cls in (Layout, Fabric):
            for args in ((1, "linked"), (2, "unknown"), (3, "swapped")):
                with self.assertRaises(ValueError):
                    cls(*args)

    def test_feedback_pins(self):
        for r, moving, terminal in ((None, 0, 0), (0., 6, 7), (-.001, 2, 3), (.999, 0, 0)):
            self.assertEqual(pins(r, False), moving)
            self.assertEqual(pins(r, True), terminal)
        for mode, expected in (("linked", 0), ("isolated", 0), ("swapped", 0),
                               ("alternating", 1), ("cost", 0)):
            f = Fabric(2, mode)
            f.clock(1, 0)
            f.clock(4, pins(-.001, False))
            self.assertEqual(f.button.left, expected)
            self.assertEqual(f.pending.left, 4)

    def test_only_the_pending_chooser_changes(self):
        f = Fabric(2, "linked")
        # Two failed terminal actions at pixel 2. Pixel 0 is never selected.
        for button in (0, 1):
            self.assertEqual(f.clock(4, 0) & 1, button)
            f.clock(0, pins(0., True))
            self.assertEqual(f.pending.left, 0)
        self.assertEqual((f.button.left, f.closed.left), (0, 4))
        self.assertEqual(f.clock(1, 0), 0)
        self.assertEqual(f.clock(4, 0), 14)
        self.assertEqual((f.button.left, f.closed.left, f.pending.left), (1, 4, 4))
        f.clock(0, pins(0., True))
        self.assertEqual(f.clock(1, 0), 1)

    def test_exhaustive_small_grids(self):
        for n, count, total, latest in ((2, 8, 24, 5), (3, 64, 384, 10), (4, 1024, 11008, 17)):
            self.assertEqual(small(n), dict(size=n, assignments=count,
                                            sum_first_win=total, latest_first_win=latest))


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE / "results.json").read_bytes())
        cls.mapping = bytes(map(int, "".join((HERE / "mapping.txt").read_text().split())))

    def test_frozen_inputs(self):
        for line in (HERE / "inputs.sha256").read_text().splitlines():
            wanted, name = line.split("  ")
            self.assertEqual(sha256((HERE / name).read_bytes()).hexdigest(), wanted, name)
        self.assertEqual(self.data["inputs_sha256"],
                         "fd7de6a628b74ac25a6f20fdfdef6bf694a7ec658c75f01d82bc4204732c6eb7")
        self.assertEqual(self.data["bsuite"], "028dede719da6a4872acf87ed13df5ade7dfd98f")

    def test_every_trace_and_score(self):
        arms = verify()["arms"]
        self.assertEqual({m: x["totals"]["wins"] for m, x in arms.items()},
                         dict(linked=190956, isolated=0, swapped=0, alternating=25, cost=209696))
        for mode, arm in arms.items():
            expected = mode in ("linked", "cost")
            self.assertEqual(arm["totals"]["score"], float(expected))
            self.assertTrue(all(r["passed"] == expected for r in arm["rows"]))
            if expected:
                self.assertEqual(arm["totals"]["final_thousand"], 21000)
                self.assertEqual(arm["totals"]["changes_after_correct"], 0)
                for r in arm["rows"]:
                    self.assertEqual(r["first_win"], r["last_loss"]+1)

    def test_swapping_silences_the_line(self):
        for n in SIZES:
            a = generate(n, "isolated", self.mapping)[0]
            b = generate(n, "swapped", self.mapping)[0]
            # The sole difference is the disconnected local exhaustion tap.
            taps = slice(RECORD.size-1, None, RECORD.size)
            self.assertEqual(a[taps].count(2), 9998)
            a[taps] = a[taps].translate(bytes(i & ~2 for i in range(256)))
            self.assertEqual(a, b)
        self.assertEqual(self.data["arms"]["swapped"]["totals"]["messages"], 0)

    def test_single_report_pairs(self):
        self.assertEqual([p["size"] for p in self.data["single_message"]], list(SIZES))
        for pair in self.data["single_message"]:
            self.assertTrue(pair["same_inputs"])
            self.assertEqual((pair["linked_button"], pair["blocked_button"]), (1, 0))
            self.assertEqual(pair["blocked_first"], pair["linked_first"]+1)
            self.assertEqual(pair["next_episode"], pair["report_episode"]+1)
            self.assertEqual((pair["linked_wins"], pair["blocked_wins"]), (2, 1))
        trace, _, at, _ = generate(10, "linked", self.mapping, 78)
        self.assertEqual(at, (72*11+2)*RECORD.size)
        self.assertEqual(select(trace, 10, 77), at)
        self.assertIsNone(select(trace, 10, None))
        self.assertIsNone(select(trace, 10, 1))

    def test_reused_discoveries(self):
        self.assertEqual(audit(), dict(report_updates=17913, terminal_updates=1131,
                                       route_corrections=304, route_report_updates=295,
                                       route_selected_interventions=21,
                                       route_first_visit_reuse=274,
                                       sender_closed_before_recipient_ever_acted=8543,
                                       sources_with_two_recipients=8543,
                                       sources_with_one_recipient=827))


if __name__ == "__main__":
    unittest.main()
