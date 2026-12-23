"""Standard-library checks. Live bsuite execution is separate."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chain_switches import BOARDS, Circuit, Clock, MODES, PRIME, TAP, TICKS, frame, simulate
from recount import LENGTHS, count, verify


class SwitchingTests(unittest.TestCase):
    def test_budget_and_drives(self):
        self.assertEqual(sum(g.size for g in BOARDS), 8)
        self.assertEqual(simulate(PRIME)[-1].bits, 160)
        self.assertEqual((TICKS, TAP), (15, (7, 7)))
        for mode in MODES:
            links = frame(mode).links
            self.assertEqual(len(links), 10 if mode == "learn" else 8)
            for program in (frame(mode, -1), frame(mode, 1),
                            frame(mode, reward=-1), frame(mode, reward=1)):
                self.assertEqual(program.links, links)
                self.assertEqual(len(program.base), TICKS)
                self.assertTrue(all(drive & ~5 == 0 for drive in program.base))
        self.assertEqual(len(set(frame("learn").links) - set(frame("cut").links)), 2)

    def test_every_orientation_and_input(self):
        checked = 0
        for mode in MODES:
            for cue, reward in ((-1, None), (0, None), (1, None), (0, 1), (0, -1)):
                program = frame(mode, cue, reward)
                clock = Clock(program)
                for old in range(256):
                    trace = simulate(program, old)
                    result = clock.run(old)
                    self.assertEqual(result, (trace[-1].bits, trace[7].active >> 7))
                    self.assertEqual(trace[-1].pending, 0)
                    selected = (old & 5) | {-1: 1, 0: 0, 1: 4}[cue]
                    if selected != 5:
                        self.assertEqual(result, count(old, mode, cue, reward))
                    checked += 1
        self.assertEqual(checked, 5120)

    def test_invalid_inputs(self):
        for args in (("bad", 1), ("learn", 2), ("learn", 0, 0), ("learn", -1, -1)):
            with self.assertRaises(ValueError):
                frame(*args)

    def test_repetition_retention_and_feedback(self):
        for sign, site in ((-1, 6), (1, 5)):
            c = Circuit("learn")
            self.assertEqual(c.bits, 0)
            for cue in (sign, sign, 0, 0):
                self.assertEqual(c.choose(cue), 0)
                self.assertEqual(c.bits & 5, 1 if sign == -1 else 4)
            c.finish(-1)
            self.assertEqual(c.bits & 0x65, 1 << site)
            self.assertEqual(c.choose(-sign), 0)
            c.finish(1)
            self.assertEqual(c.choose(sign), 1)
            self.assertEqual(c.choose(0), 1)

    def test_four_reward_mappings(self):
        # Diagnostic only. Exercise either order and both constant teachers too.
        cases = 0
        for targets, first, length in product(product(range(2), repeat=2), (-1, 1), LENGTHS):
            c = Circuit("learn")
            losses = []
            for i, sign in enumerate((first, -first, first, -first)):
                for t in range(length+1):
                    action = c.choose(sign if t < 2 else 0)
                correct = targets[int(sign > 0)]
                if action != correct:
                    losses.append(i)
                c.finish(1 if action == correct else -1)
            self.assertEqual(len(losses), sum(targets))
            self.assertTrue(all(i < 2 for i in losses))
            self.assertEqual(c.bits & 0x65, targets[0]*64 + targets[1]*32)
            cases += 1
        self.assertEqual(cases, 184)

    def test_clearing_cannot_erase_a_visible_cue(self):
        c = Circuit("erase")
        self.assertEqual([c.choose(cue) for cue in (1, 1, 0)], [1, 1, 0])


class EvidenceTests(unittest.TestCase):
    def test_frozen_inputs(self):
        for line in (HERE / "inputs.sha256").read_text().splitlines():
            wanted, name = line.split("  ")
            self.assertEqual(sha256((HERE / name).read_bytes()).hexdigest(), wanted, name)

    def test_every_trace_and_score(self):
        arms = verify()
        self.assertEqual(arms["learn"]["totals"]["correct"], 229_977)
        self.assertEqual(arms["given"]["totals"]["correct"], 230_000)
        self.assertEqual(arms["cut"]["totals"]["passed"], 0)
        self.assertEqual([r["length"] for r in arms["erase"]["rows"] if r["passed"]], [1])
        for row in arms["learn"]["rows"]:
            self.assertEqual((row["first_loss"], row["losses"], row["losses_on_repeat"]), (1, 1, 0))
            self.assertTrue(row["passed"])


if __name__ == "__main__":
    unittest.main()
