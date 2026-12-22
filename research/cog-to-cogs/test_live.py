"""Loopback study checks that do not require a model or server."""
from collections import Counter
from io import BytesIO
import os
import struct
import unittest

from live import schedule, verifier
from live_check import check


class LiveTest(unittest.TestCase):
    def test_order(self):
        rows = list(schedule())
        self.assertEqual(len(rows), 192)
        self.assertEqual(len(set(rows)), len(rows))
        self.assertEqual(set(i for i, *_ in rows),
                         {14*k + j for k in range(4) for j in (0, 1, 2, 3, 9, 11)})
        for offset in range(8):
            counts = Counter(row[1:] for row in rows[offset::8])
            self.assertEqual(set(counts.values()), {3})
        for j in range(0, len(rows), 2):
            self.assertEqual(rows[j][:3], rows[j+1][:3])

    def test_incremental_check(self):
        stats = {}
        fields = ["How many cups does the Tray have, and how many are blue?",
                  "The inventory lists 15 spoons.", "The Tray combines 4 red cups with 13 blue cups."]
        first = "The Tray contains 4 red cups and 13 blue cups."
        with verifier(True, stats) as fd:
            for suffix, result in (("", b"0"), (" The total is 17 cups.", b"1")):
                for text in fields + [first + suffix]:
                    data = text.encode()
                    os.write(fd, struct.pack("=I", len(data))+data)
                self.assertEqual(os.read(fd, 1), result)
        self.assertEqual([x["accept"] for x in stats["records"]], [False, True])

    def test_truncated_input(self):
        with self.assertRaises(EOFError):
            check(BytesIO(struct.pack("=I", 2) + b"x"))
        with self.assertRaises(ValueError):
            check(BytesIO(struct.pack("=I", 0)))
