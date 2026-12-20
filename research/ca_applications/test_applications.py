"""Small regression tests; the standalone scripts run the exhaustive studies."""

import unittest
import wave
from itertools import product
from pathlib import Path

import activity
import events
import fixture
import imaging
import inspection
import music
from learn import simulate


class Routing(unittest.TestCase):
    def test_multiplicity(self):
        values = (7, 2, 7, 4, 2)
        self.assertEqual(events.sample(values, 5, tagged=False).labels(5), (2, 4, 7))
        tags = events.sample(values, 5, tagged=True).labels(5)
        self.assertEqual([divmod(v, 5) for v in tags], [(2, 1), (2, 4), (4, 3), (7, 0), (7, 2)])
        self.assertEqual(events.collect((None, None), 1).events, ())
        with self.assertRaises(ValueError):
            events.collect((0, -1), 1)

    def test_reusable_dual_readout(self):
        state = 0
        for bits in product((0, 1), repeat=5):
            for k in range(1, 6):
                ports, result = events.snapshot(events.vote(bits, k), state)
                self.assertEqual(ports, tuple(i for i in range(4, -1, -1) if bits[i])[:k+1])
                self.assertEqual(result.answer, sum(bits) >= k)
                self.assertEqual(result.state, 0)
                state = result.state

    def test_stuck_reading_and_two_bad_majorities(self):
        self.assertEqual(fixture.run(((0,)*3,)*3)[2], 1)
        self.assertEqual(fixture.run(((0,)*3,)*4)[2], 0)
        # Pin 0 expects 0001. Corrupt two majorities; 1101 is legal for pin 3.
        self.assertEqual(fixture.run(((1, 0, 1), (1, 1, 0), (0,)*3, (1,)*3))[2], 8)

    def test_record_and_working_copy_faults(self):
        groups = tuple((v,)*3 for v in (1, 0, 1, 1))  # pin 5
        _, state, survivors, _ = fixture.run(groups)
        self.assertEqual(survivors, 32)
        program, taps = activity.direct()

        def read(mask):
            # Deliberate fault after training. No scoring oracle feeds the program.
            trace = simulate(program, state ^ mask)
            values = [(trace[t].active >> j) & 1 for t, j in taps]
            return list(zip(values[::2], values[1::2]))

        expected = [((x >> 5) & 1, 1-((x >> 5) & 1)) for x in range(256)]
        self.assertEqual(read(0), expected)
        self.assertEqual(read(1 << 5), expected)  # pin 1's frozen exclusion
        self.assertEqual(read(1 << 26), [(0, 0)]*256)  # suppress pin 5
        self.assertEqual(read(1 << 6).count((1, 1)), 128)  # reactivate pin 1
        swapped = read((1 << 6) | (1 << 26))
        self.assertTrue(all(a != b for a, b in swapped))
        self.assertEqual(sum(v != r for v, r in zip(swapped, expected)), 128)

    def test_inspection_and_substitution(self):
        self.assertEqual(inspection.inspect(3, 2, range(64)), 64)
        code = inspection.words(3)
        self.assertEqual(code[134][:10], code[150][:10])
        self.assertNotEqual(code[134][10], code[150][10])
        table = inspection.decoder(code, 3)
        mixed = bytearray(code[2])
        mixed[0] = code[10][0]
        self.assertEqual(table[bytes(mixed)], 2)
        mixed[2] = code[10][2]
        self.assertNotIn(bytes(mixed), table)

    def test_guard_and_span_codec(self):
        columns = [bytes([1])*16, bytes(16), bytes((0, 1))*8, bytes((1, 0))*8]*4
        edges = list(imaging.columns(columns))
        self.assertEqual(edges[0], b"\1"+bytes(15)+b"\1")
        decoded = imaging.unpack_spans(imaging.spans(edges))
        self.assertEqual([decoded[i::16] for i in range(16)], columns)
        with self.assertRaises(ValueError):
            imaging.spans([e[:-1] for e in edges])

    def test_instrument(self):
        code = inspection.words(3)
        a, b = (code[music.prepare(8, d).state] for d in (0, 1))
        self.assertEqual(sorted(a), sorted(b))
        self.assertEqual(sum(i != j for i, j in zip(a, b)), 10)
        with wave.open(str(Path(__file__).with_name("one_tick.wav")), "rb") as wav:
            self.assertEqual((wav.getframerate(), wav.getnframes()), (16000, 192000))


if __name__ == "__main__":
    unittest.main()
