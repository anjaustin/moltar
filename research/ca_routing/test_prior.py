"""A protected reading, a stored reference and a two-bit discrepancy counter.

Run offline: python3 -B -S research/ca_routing/test_prior.py -v
"""

import unittest
from dataclasses import replace
from itertools import product

from fabric import Frame, Grid
from test_changes import by_changes, by_order

GRID = Grid(6, 2)
PAIRS = tuple(product(range(2), repeat=2))
STATES = tuple(product(range(2), range(4)))
POLICIES = ("hold", "record", "return", "correct", "invert")


def word(q, m):
    """Specification and test fixture only. Upper row: 0 1 q 1 low high."""
    return (10 | (q << 2) | (m << 4)) << 6


def frame(events, taps, ticks=18):
    drive = [0]*ticks
    for t, site in events:
        if site not in GRID.ports or drive[t] & (1 << site):
            raise ValueError("invalid launch")
        drive[t] |= 1 << site
    return Frame(GRID, tuple(drive), taps)


def pair(a, b, mode):
    # Both data times depend on just their own raw bit. No reference, counter,
    # hidden field, label or previous answer is available to this encoder.
    base = [(0 if a else 3, 0), (1 if b else 5, 0), (7, 1), (8, 6), (15, 5)]
    if mode == "enroll":
        return frame(base + [(5, 2), (6, 2), (7, 2), (12, 4)], ((3, 7),))
    t = {"hold": 13, "record": 6, "predict": 7, "low": 4}[mode]
    taps = {"predict": ((9, 11),), "low": ((6, 11),)}.get(mode, ((3, 7), (6, 9)))
    return frame(base + [(4, 2), (11, 3), (t, 4)], taps)


PREDICT = pair(0, 0, "predict")
LOW = pair(0, 0, "low")
TAIL = (frame([], (), 4), frame([(0, 4), (1, 4), (3, 5)], (), 4))
NEGATE = frame([(t, 4) for t in range(4)] + [(0, 5), (3, 5)], (), 5)
SETUP = frame([(6*i, 6) for i in range(10)], (), 60)


def example(start, inputs, policy):
    """External controller sees one optional bit. The other taps are for scoring."""
    if policy == "correct":
        out = correction(start, inputs).run(start)
        return out.answer & 1, (out.answer >> 1) & 1, (out.answer >> 2) & 1, out.state
    prediction = PREDICT.query(start)
    old_low = LOW.query(start)
    enable = {"hold": 0, "record": 0, "return": old_low, "invert": 1-old_low}[policy]
    drive = pair(*inputs, "hold" if policy == "hold" else "record")
    reading = drive.run(start)
    end = TAIL[enable].run(reading.state)
    return prediction, reading.answer & 1, reading.answer >> 1, end.state


def chained(*parts):
    inputs, taps = [], []
    for part in parts:
        taps.extend((len(inputs)+t, i) for t, i in part.probes)
        inputs.extend(part.inputs)
    return Frame(GRID, tuple(inputs), tuple(taps))


def assessment(inputs, *, replay=None):
    """Undo the record using the same pair. Override replay only to inject a fault."""
    record = pair(*inputs, "record")
    repeat = record if replay is None else pair(*replay, "record")
    return chained(PREDICT, record, LOW, NEGATE, replace(repeat, probes=()), NEGATE)


def correction(start, inputs):
    """Select the tail with only the error tap, then replay with scoring taps."""
    trial = assessment(inputs)
    error_only = replace(trial, probes=trial.probes[-1:])
    return chained(trial, TAIL[error_only.run(start).answer])


def launches(f):
    return sum((mask >> i) & 1 for mask in f.inputs for i in range(f.grid.size))


class PriorTests(unittest.TestCase):
    def check(self, f, start):
        ref = by_changes(f, start)
        self.assertIsNotNone(ref)
        self.assertEqual(ref, by_order(f, start))
        for i, times in enumerate(ref.times):
            taps = tuple((t, i) for t in range(len(f.inputs)))
            r = replace(f, probes=taps).run(start)
            self.assertEqual((r.answer, r.state, r.mergers), (times, ref.final, ref.mergers))
        r = f.run(start)
        self.assertEqual(r.answer, sum(((ref.times[i] >> t) & 1) << j
                                       for j, (t, i) in enumerate(f.probes)))
        blind = replace(f, probes=()).run(start)
        self.assertEqual((blind.state, blind.mergers), (r.state, r.mergers))
        return r

    def test_isolation_and_controls(self):
        # Only sites 0,1,6 are strict predecessors of the evidence tap, site 7.
        free = [i for i in range(12) if i not in (0, 1, 6)]
        cases = rejected = leaked = missed = 0
        for a, b in PAIRS:
            f = pair(a, b, "hold")
            log = pair(a, b, "record")
            for bits in range(1 << len(free)):
                s = sum(((bits >> j) & 1) << i for j, i in enumerate(free))
                self.assertEqual(f.query(s) & 1, a & b)
                # Two east exits in a row can send the reference directly into
                # the injection at site 4. The prepared code excludes this.
                if s & 12 == 12:
                    with self.assertRaisesRegex(ValueError, "occupied injection at tick 6"):
                        log.run(s)
                    rejected += 1
                else:
                    self.assertEqual(log.run(s).answer & 1, a & b)
                cases += 1
            for m in range(4):
                clean = f.query(word(0, m)) & 1
                self.assertEqual(clean, f.query(word(1, m)) & 1)
                # Leak the high reference into the first switch as well.
                leaked += clean != (f.query(word(1, m) | 1) & 1)
            wrong = replace(f, probes=((4, 7),))
            for q, m in STATES:
                missed += wrong.query(word(q, m)) != (a & b)
        self.assertEqual((cases, rejected, leaked, missed), (2048, 512, 8, 8))
        print(f"Hold: {cases} readings; log rejected: {rejected}; leak: {leaked}/16; late: {missed}/32")

    def test_enroll_and_read(self):
        self.assertEqual(GRID.load(0, (6,)*10), word(0, 0))
        for q, m in STATES:
            s = word(q, m)
            for f, expected in ((PREDICT, q ^ (m & 1)), (LOW, m & 1)):
                self.assertEqual(f.query(s), expected)
                self.assertEqual(self.check(f, s).state, s)
            for k, tail in enumerate(TAIL):
                self.assertEqual(self.check(tail, s).state, word(q, (m-k) % 4))
        for m, (a, b) in product(range(4), PAIRS):
            r = self.check(pair(a, b, "enroll"), word(0, m))
            self.assertEqual((r.answer, r.state), (a & b, word(a & b, m)))
        again = pair(1, 1, "enroll").run(word(1, 0))
        self.assertEqual(again.state, 1152)  # An enrollment cannot blindly overwrite.

    def test_physical_disagreement_and_correction(self):
        writes = stale = 0
        for (q, m), (a, b) in product(STATES, PAIRS):
            e, p = a & b, q ^ (m & 1)
            d = q ^ e
            s = word(q, m)
            hold, log = (pair(a, b, mode) for mode in ("hold", "record"))
            self.assertEqual(hold.query(s), e + 2*d)
            h, r = self.check(hold, s), self.check(log, s)
            self.assertEqual(r.answer, h.answer)
            self.assertEqual(r.state, word(q, (m-d) % 4))
            self.assertEqual(r.mergers, ((7, 1 << 10),) if d else ())
            # The record's low bit after the write reports the actual forecast error.
            self.assertEqual(LOW.query(r.state), p ^ e)
            diagnostic = self.check(chained(PREDICT, log, LOW), s)
            self.assertEqual(diagnostic.answer, p + 2*e + 4*d + 8*(p ^ e))
            writes += r.state != s
            stale += d != (p ^ e)
            # Run all frames back-to-back. The only choice is the old low bit.
            live = chained(PREDICT, LOW, log, TAIL[LOW.query(s)], PREDICT)
            run = self.check(live, s)
            self.assertEqual((len(live.inputs), launches(live)), (76, 32+3*(m & 1)))
            self.assertEqual(run.answer, p + 2*(m & 1) + 4*e + 8*d + 16*e)
            self.assertEqual(run.state, word(q, (m-d-(m & 1)) % 4))
            self.assertEqual(example(s, (a, b), "return"), (p, e, d, run.state))
            for policy, expected in (("hold", p), ("record", p ^ d),
                                     ("return", e), ("invert", 1-e)):
                before, evidence, conflict, end = example(s, (a, b), policy)
                self.assertEqual((before, evidence, conflict, PREDICT.query(end)),
                                 (p, e, d, expected))
        self.assertEqual((writes, stale), (16, 16))
        print(f"32 cases: {writes} writes; reference conflict differs from forecast error in {stale}")

    def test_negation_and_error_only_feedback(self):
        # All drives of at most 5 ticks restricted to sites 4 and 5. Include
        # silence, simultaneous launches, and all placements of idle ticks.
        witnesses = []
        for ticks in range(1, 6):
            for masks in product((0, 16, 32, 48), repeat=ticks):
                f = Frame(GRID, masks, ())
                try:
                    if all(f.run(word(q, m)).state == word(q, -m % 4) for q, m in STATES):
                        witnesses.append(f)
                except ValueError as exc:
                    self.assertRegex(str(exc), "occupied injection|incomplete frame")
        self.assertEqual(witnesses, [NEGATE])
        for q, m in STATES:
            r = self.check(NEGATE, word(q, m))
            self.assertEqual(r.state, word(q, -m % 4))
            self.assertEqual(r.mergers, () if m & 1 else ((4, 1 << 11),))

        writes = false_alarms = misses = extra_changes = 0
        for (q, m), inputs in product(STATES, PAIRS):
            s = word(q, m)
            p, e = PREDICT.query(s), inputs[0] & inputs[1]
            d, error = q ^ e, p ^ e
            trial = assessment(inputs)
            self.assertEqual(trial.probes, ((9, 11), (21, 7), (24, 9), (42, 11)))
            probe = self.check(trial, s)
            self.assertEqual((probe.state, probe.answer), (s, p + 2*e + 4*d + 8*error))
            live = correction(s, inputs)
            out = self.check(live, s)
            self.assertEqual((len(live.inputs), launches(live)), (86, 44+3*error))
            self.assertEqual(out.state, word(q, (m-error) % 4))
            self.assertEqual(PREDICT.query(out.state), e)
            self.assertEqual(out.state == s, p == e)
            writes += out.state != s
            fast = example(s, inputs, "return")[3]
            extra_changes += bool(p == e and fast != s)
            # Use the reference disagreement instead, leaving assessment intact.
            wrong = chained(trial, TAIL[(probe.answer >> 2) & 1]).run(s)
            self.assertEqual(wrong.state, pair(*inputs, "record").run(s).state)
            false_alarms += bool(d and not error)
            misses += bool(error and not d)
        self.assertEqual((writes, false_alarms, misses, extra_changes), (16, 8, 8, 8))
        print(f"Error return: {writes}/32 writes; reference instead: {false_alarms} false, {misses} missed")

    def test_continuous_replay_from_blank(self):
        for (policy, ticks), history in product((("return", 270), ("correct", 354)),
                                                product(PAIRS, repeat=4)):
            parts = [SETUP, pair(*history[0], "enroll")]
            s = chained(*parts).run(0).state
            for inputs in history[1:]:
                # Record only the actual return bits, then replay without resets.
                if policy == "correct":
                    parts.append(correction(s, inputs))
                else:
                    parts.extend((PREDICT, LOW, pair(*inputs, "record"), TAIL[LOW.query(s)]))
                s = example(s, inputs, policy)[3]
            full = chained(*parts, PREDICT)
            out = self.check(full, 0)
            forecasts = [(out.answer >> i) & 1 for i in (1, 5, 9, 13)]
            self.assertEqual(forecasts, [a & b for a, b in history])
            self.assertEqual((len(full.inputs), out.state), (ticks, s))

    def test_replay_faults(self):
        failures = 0
        for (q, m), original, replay in product(STATES, PAIRS, PAIRS):
            start = word(q, m)
            trial = assessment(original, replay=replay)
            result = self.check(trial, start)
            e, other = (a & b for a, b in (original, replay))
            self.assertEqual(result.answer, assessment(original).run(start).answer)
            self.assertEqual(result.state, word(q, (m - (q ^ e) + (q ^ other)) % 4))
            self.assertEqual(result.state == start, e == other)
            end = TAIL[result.answer >> 3].run(result.state)
            self.assertEqual(PREDICT.query(end.state), other)
            failures += PREDICT.query(end.state) != e
        self.assertEqual(failures, 48)
        print(f"Wrong replay predicate: {failures}/128 failures, all original readings preserved")

    def test_prediction_and_relapse(self):
        first = GRID.load(0, (6,)*10)
        expected = {
            "hold": ([6, 6, 6, 6, 6], 96, 0),
            "record": ([6, 0, 6, 0, 6], 120, 6),
            "return": ([6, 0, 0, 0, 0], 96, 6),
            "correct": ([6, 0, 0, 0, 0], 96, 6),
            "invert": ([6, 16, 16, 16, 16], 160, 0),
            "last": ([6, 0, 0, 0, 0], 96, 6),
            "zero": ([4, 4, 4, 4, 4], 64, 3),
        }

        def predict(policy, boot, history):
            if policy == "zero":
                return 0
            if policy == "last":
                a, b = history[-1] if history else boot
                return a & b
            s = pair(*boot, "enroll").run(first).state
            for inputs in history:
                s = example(s, inputs, policy)[3]
            return PREDICT.query(s)

        for policy in (*POLICIES, "last", "zero"):
            repeated = [0]*5
            reversal = 0
            for boot, x in product(PAIRS, repeat=2):
                for n in range(5):
                    repeated[n] += predict(policy, boot, (x,)*n) != (x[0] & x[1])
                if (boot[0] & boot[1]) != (x[0] & x[1]):
                    reversal += predict(policy, boot, (x,)) != (boot[0] & boot[1])
            crossed = sum(predict(policy, boot, (x, y)) != (target[0] & target[1])
                          for boot, x, y, target in product(PAIRS, repeat=4))
            balanced = sum(predict(policy, boot, (x, y)) != target[0]
                           for boot, x, y, target in product(((0, 0), (1, 1)), repeat=4))
            self.assertEqual(balanced, 8)
            self.assertEqual((repeated, crossed, reversal), expected[policy])
            print(f"{policy:7s} repeated /16: {repeated}; all /256: {crossed}; reverse /6: {reversal}")


if __name__ == "__main__":
    unittest.main()
