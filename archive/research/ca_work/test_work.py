"""Short tests. Run the research scripts separately for the full enumeration."""

import unittest
from itertools import product

import bench
import costs
import evidence
import moto
import read_times
import recovery
from circuit import (
    HERE,
    Engine,
    Program,
    Step,
    audit,
    count,
    lesson,
    outputs,
    record,
    simulate,
    sweep,
    word,
)


def trial(codes, cut=None):
    p, snapshots, early, _ = recovery.compile_recovery(cut_pin=cut)
    drives = recovery.inputs(p, snapshots, codes)
    trace = Engine(p).run(inputs=drives)
    if trace != simulate(Program(p.boards, drives, p.links)):
        raise ValueError("reference mismatch")
    recovery.locked(trace, snapshots)
    return trace, recovery.pick(trace, early), 255 ^ record(8, trace[-1].bits >> recovery.FINAL, 0)


class Work(unittest.TestCase):
    def test_layout_preserves_meaning(self):
        for x in range(256):
            self.assertEqual(word(word(x, True), True), x)
            self.assertEqual(word(x ^ 255, True), word(x, True) ^ 255)
        for backward in (False, True):
            ordinary, reversed_pins = (costs.episode(4, r, False, drives=bench.order(backward)) for r in (0, 1))
            self.assertEqual(ordinary[0], reversed_pins[0])
            sign = -1 if backward else 1
            self.assertEqual(ordinary[1]["ask_visits"]-reversed_pins[1]["ask_visits"], 2400*sign)
            self.assertEqual(ordinary[1]["teach_visits"]-reversed_pins[1]["teach_visits"], 15*sign)

    def test_one_survivor_floor(self):
        for d in range(1, 11):
            n = 1 << d
            for x in (0, (1 << n)-1):
                self.assertEqual(costs.law(n, 1, x), (3*n+3*d, 2*d))
                self.assertEqual(costs.law(n, 0, x), (3*n, 0))

    def test_first_saving_including_training(self):
        # The all-zero request and its complement were already determined.
        # Only the amount of evidence behind that same decision changes.
        for rev, j in product((False, True), range(8)):
            p, taps = sweep(rev)
            query = Program(p.boards, p.base[:22], tuple(w for w in p.links if w.tick < 22)).check()
            plain = trained = debt = 0
            for drive in bench.order(False):
                tr = simulate(lesson(word(drive, rev), drive >> j & 1), trained)
                debt += audit(tr, trained)[0]
                trained = tr[-1].bits
            teaching = debt
            for k in range(1, 29):
                a, b = simulate(query, plain), simulate(query, trained)
                self.assertEqual((outputs(a, taps[:2]), outputs(b, taps[:2])), (b"\1", b"\1"))
                self.assertEqual((audit(a, plain)[0], audit(b, trained)[0]), (59, 33))
                plain, trained = a[-1].bits, b[-1].bits
                debt += 33-59
                if debt < 0:
                    break
            self.assertIn((teaching, k), {(704, 28), (695, 27), (689, 27), (680, 27)})

    def test_recovery_and_shared_failure(self):
        # 0001 identifies pin 0. 1101 identifies pin 3. First response is bit 0.
        cases = [((11, 8, 8), 0, 1), ((11, 11, 8), 8, 8), ((0, 8, 8), 0, 1), ((0, 8, 11), 0, 0)]
        for codes, release, live in cases:
            tr, allowed, winner = trial(codes)
            self.assertEqual((allowed, winner), (release, live))
            self.assertEqual(tr[135].bits & ((1 << 92)-1), tr[-1].bits & ((1 << 92)-1))
        _, _, live = trial((11, 8, 8), cut=3)
        self.assertEqual(live, 9)

    def test_restoration_can_fail_freeze(self):
        with self.assertRaisesRegex(ValueError, "reactivation"):
            audit([Step(1, 0, 0), Step(1, 1, 0)], initial=1)
        p, times, _, _ = recovery.compile_recovery()
        tr = Engine(p).run(inputs=recovery.inputs(p, times, (8, 8, 8)))
        tr[142] = tr[142]._replace(active=tr[142].active | 4)
        with self.assertRaisesRegex(ValueError, "retired"):
            recovery.locked(tr, times)

    def test_placement_search(self):
        data = costs.placements()
        self.assertEqual(sum(data["tree_totals"].values()), 40320)
        self.assertEqual(data["tree_totals"][79872], 128)
        self.assertEqual(data["single_question"], [52, 46])

    def test_legacy_moto_exceptions(self):
        self.assertEqual(evidence.parity()["raw"]["extra"], 288)
        self.assertEqual(evidence.tiles()["increases"][0]["outputs"], [1, 1])

    def test_timing_and_controls(self):
        for backward, name in enumerate(read_times.REPORTS):
            client, header, prefix = moto.PLANS[backward]
            self.assertEqual(bench.sha(bench.render(backward)), header)
            rows = read_times.read(name)
            for a, b in rows["between", "events"]:
                self.assertTrue(all((x < y) if backward else (x > y) for x, y in zip(a, b)))
            raw = (HERE / name / "stdout.txt").read_bytes()
            self.assertEqual(bench.sha(raw.partition(b"ns 0 0 ")[0]), prefix)
            self.assertIn(client, (HERE / name / "run.json").read_text())
            with self.assertRaisesRegex(ValueError, "query response"):
                read_times.parse(raw.replace(b"answers 0 0 1", b"answers 0 0 2", 1), backward)

    def test_taps_are_not_an_external_teacher(self):
        p, times, _, _ = recovery.compile_recovery()
        for codes in product((0, 8, 11), repeat=3):
            drives = recovery.inputs(p, times, codes)
            self.assertEqual(sum(count(x) for x in drives), 576)
            self.assertFalse(any(x >> recovery.FINAL for x in drives))


if __name__ == "__main__":
    unittest.main()
