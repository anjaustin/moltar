"""Verify literal inactivity, including every intermediate tick."""

import unittest
from collections import Counter
from dataclasses import replace
from itertools import product

from fabric import Frame
from frozen import CORE, GRID, READER, REPAIR, Frozen, enroll, sense
from test_changes import by_changes, by_order
from test_prior import PAIRS, STATES, correction, launches, word


def join(*parts):
    events, taps = [], []
    for f in parts:
        taps.extend((t+len(events), i) for t, i in f.probes)
        events.extend(f.inputs)
    return Frame(GRID, tuple(events), tuple(taps))


def visits(trace, mask):
    # Include every set time bit; the replay also runs on Python 3.9.
    return sum((times >> t) & 1 for i, times in enumerate(trace.times)
               if mask & (1 << i) for t in range(times.bit_length()))


class FrozenTests(unittest.TestCase):
    def trace(self, f, start):
        history = by_changes(f, start)
        self.assertIsNotNone(history)
        self.assertEqual(history, by_order(f, start))
        for i, times in enumerate(history.times):
            taps = tuple((t, i) for t in range(len(f.inputs)))
            r = replace(f, probes=taps).run(start)
            self.assertEqual((r.answer, r.state, r.mergers), (times, history.final, history.mergers))
        return history

    def test_reader_never_enters_core(self):
        # Any of 4096 core words; both values of the reader's upper switch.
        cases = 0
        for a, b in PAIRS:
            f = sense(a, b)
            for bits in range(1 << 13):
                s = (bits & 63) | ((bits >> 6) << 7)
                r = f.run(s)
                self.assertEqual((r.answer, r.state, r.mergers), (a & b, s, ()))
                trace = by_changes(f, s)
                self.assertEqual(visits(trace, CORE), 0)
                self.assertEqual(visits(trace, READER), 6)
                cases += 1
        self.assertEqual(cases, 32768)
        print(f"{cases} sensor checks; 0 changes to protected sites, 6 reader changes each")

    def test_lock_and_explicit_repair(self):
        for a, b in PAIRS:
            boot = enroll(a, b)
            self.assertEqual((len(boot.inputs), launches(boot)), (96, 27))
            field = self.trace(boot, 0).final
            self.assertEqual(field, (word(a & b, 0) << 1) | (1 << 13))
            self.assertEqual(Frozen.start(a, b), Frozen(field, a & b))
        self.assertEqual((len(REPAIR.inputs), launches(REPAIR)), (22, 11))
        quiet = changed = 0
        for (q, m), top, (a, b), grant in product(STATES, range(2), PAIRS, (False, True)):
            s = (word(q, m) << 1) | (top << 13)
            p, e = q ^ (m & 1), a & b
            old = Frozen(s, p)
            value, new = old.check(a, b, repair=grant)
            self.assertEqual(value, e)
            self.assertEqual(old.check(a, b), (e, old))
            write = grant and p != e
            f = join(sense(a, b), REPAIR) if write else sense(a, b)
            trace = self.trace(f, s)
            self.assertEqual(trace.final, new.field)
            self.assertEqual(new.field & CORE, word(q, (m-write) % 4) << 1)
            self.assertEqual(new.field & (1 << 6), 0)
            self.assertEqual(new.forecast, e if write else p)
            if write:
                changed += 1
                self.assertGreater(visits(trace, CORE), 0)
                # No standing permission: the new value is locked immediately.
                for x, y in PAIRS:
                    self.assertEqual(new.check(x, y), (x & y, new))
            else:
                quiet += 1
                self.assertEqual(new, old)
                self.assertEqual(visits(trace, CORE), 0)
        self.assertEqual((quiet, changed), (96, 32))
        print(f"128 transitions: {quiet} untouched, {changed} authorized corrections")

    def test_continuous_from_blank(self):
        # Keep every sequence of grants independent of the data.
        n = 0
        for history, grants in product(product(PAIRS, repeat=4), product((False, True), repeat=3)):
            first, *rest = history
            parts = [enroll(*first)]
            state = Frozen.start(*first)
            expected = [state.forecast]
            inactive = []
            tick = 96
            for inputs, grant in zip(rest, grants):
                start = tick
                e, new = state.check(*inputs, repair=grant)
                parts.append(sense(*inputs))
                expected.append(e)
                tick += 8
                inactive.append((start, tick))
                if grant and state.forecast != e:
                    parts.append(REPAIR)
                    expected.append(e)
                    tick += 22
                state = new
            f = join(*parts)
            r = f.run(0)
            self.assertEqual((len(f.inputs), r.state), (tick, state.field))
            self.assertEqual(r.answer, sum(v << i for i, v in enumerate(expected)))
            trace = by_order(f, 0)
            self.assertEqual((trace.final, trace.mergers), (state.field, r.mergers))
            for start, end in inactive:
                mask = ((1 << (end-start))-1) << start
                self.assertFalse(any(times & mask for i, times in enumerate(trace.times)
                                     if CORE & (1 << i)))
            n += 1
        self.assertEqual(n, 2048)
        print(f"{n} continuous histories from blank including all three-check permission patterns")

    def test_restoring_is_not_freezing(self):
        counts = Counter()
        for (q, m), (a, b) in product(STATES, PAIRS):
            if q ^ (m & 1) == a & b:
                s = word(q, m)
                trace = by_changes(correction(s, (a, b)), s)
                self.assertEqual(trace.final, s)
                self.assertTrue(all(trace.times))
                counts[visits(trace, 4095)] += 1
        self.assertEqual(counts, {118: 8, 120: 8})
        print("Old correct forecasts: all 12 sites active;", dict(counts), "changes: cases")

    def test_faults(self):
        with self.assertRaises(TypeError):
            Frozen.start(1, 1).check(0, 0, repair="false")
        # Freezing all switches disables the sensor's alternation too.
        errors = missed = rejected = 0
        for (q, m), top, (a, b) in product(STATES, range(2), PAIRS):
            s = (word(q, m) << 1) | (top << 13)
            f = sense(a, b)
            padded = replace(f, inputs=(*f.inputs, 0))
            errors += padded.run(s, freeze=True).answer != (a & b)
            # Deliberately corrupt the only host-side prediction bit.
            p = q ^ (m & 1)
            faulty = Frozen(s, 1-p)
            if p != (a & b):
                self.assertEqual(faulty.check(a, b, repair=True), (a & b, faulty))
                missed += 1
            else:
                with self.assertRaisesRegex(ValueError, "repair rejected"):
                    faulty.check(a, b, repair=True)
                rejected += 1
        self.assertEqual((errors, missed, rejected), (16, 32, 32))
        print(f"Global freeze: {errors}/64 wrong; corrupt latch: {missed} missed, {rejected} rejected")


if __name__ == "__main__":
    unittest.main()
