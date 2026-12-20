"""Targeted negative controls. Full enumerations are checked in verify_redteam.py."""

import unittest
from itertools import product

import ablation
import attack
import pairs
import trial
import verify_redteam
from circuit import Engine, Program, audit, outputs, record, simulate


class RedTeam(unittest.TestCase):
    def test_sealed_baseline(self):
        self.assertEqual(attack.source_check(), 118)

    def test_immediate_answer_is_unsafe(self):
        for r in (0, 1):
            rows, _ = attack.run_stream(0, r, 1)
            self.assertEqual([s["wrong"] for s in rows], [16, 64, 128, 0])
            self.assertEqual(rows[0]["first_wrong"], [1])
            self.assertEqual(rows[-1]["reject"], 256)

    def test_same_price_wrong_pin(self):
        clean, _ = attack.run_stream(0, False, 0)
        altered, _ = attack.run_stream(0, False, 3)
        for x, y in zip(clean, altered):
            for k in ("ask", "teach", "defer", "reject"):
                self.assertEqual(x[k], y[k])
        self.assertEqual(sum(t["wrong"] for t in altered), 336)

    def test_code_disagreement(self):
        self.assertEqual(attack.releases()["in_budget"], {
            "released": 128, "forced_but_withheld": 128, "ambiguous": 112})

    def test_hidden_reactivation(self):
        self.assertEqual(attack.hidden_write()["last_changed_step"], 132)
        r = attack.rec
        p, ss, _, _ = r.compile_recovery()
        cut = Program(p.boards, r.inputs(p, ss, (8,)*3), p.links[:360]+p.links[361:])
        with self.assertRaisesRegex(ValueError, "reactivation"):
            audit(simulate(cut), banks=r.BANKS)

    def test_bypass_needs_single_write(self):
        r = attack.rec
        p, ss, early, final = r.compile_recovery()
        for codes in ((8, 8, 8), (11, 8, 8), (0, 8, 11)):
            drives = r.inputs(p, ss, codes)
            q, mask = ablation.bypass(Program(p.boards, drives, p.links), r.BANKS)
            a, b = Engine(p).run(inputs=drives), simulate(q)
            self.assertEqual(b[-1].bits, a[-1].bits & ~mask)
            for taps in (early, final):
                self.assertEqual(r.pick(a, taps), r.pick(b, taps))
            self.assertEqual(record(8, b[-1].bits >> r.FINAL, 1), record(8, a[-1].bits >> r.FINAL, 0))
            readout, taps = r.final_reader(q)
            self.assertEqual(outputs(readout.run(a[-1].bits), taps), outputs(readout.run(b[-1].bits), taps))
        p = Program(p.boards, r.inputs(p, ss, (8,)*3), p.links[:360]+p.links[361:])
        q, mask = ablation.bypass(p, r.BANKS)
        self.assertTrue(any((a.active ^ b.active) & ~mask for a, b in zip(simulate(p), simulate(q))))

    def test_timing_reversals(self):
        for checker in (trial, pairs):
            data = (checker.CAPTURE / "stdout.txt").read_bytes()
            values = verify_redteam.labeled(data, checker is trial)
            if checker is trial:
                for w, o, r in product(range(4), range(2), range(2)):
                    self.assertEqual(trial.stats(values, (w, o, 0, r), (w, o, 3, r))[5], 24)
                for o in range(2):
                    self.assertEqual(trial.stats(values, (1, o, 0, o), (1, o, 0, 1-o))[5], 24)
            else:
                for g, timer in product(range(16), range(2)):
                    self.assertEqual(trial.stats(values, (g, 0), (g, 1), timer)[5], 24 if g < 12 else 0)

    def test_capture_errors(self):
        for checker in (trial, pairs):
            data = (checker.CAPTURE / "stdout.txt").read_bytes()
            tail = data[data.index(b"ns 0 0 "):]
            invalid = tail.replace(b"ns 0 0 ", b"ns 0 1 ", 1)
            with self.assertRaisesRegex(ValueError, "order"):
                checker.times(invalid)
            with self.assertRaisesRegex(ValueError, "count"):
                checker.times(tail[:-100])
            with self.assertRaisesRegex(ValueError, "panel"):
                verify_redteam.labeled(data.replace(tail, invalid), checker is trial)


if __name__ == "__main__":
    unittest.main()
