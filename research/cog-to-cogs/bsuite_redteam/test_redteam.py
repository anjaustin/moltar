"""Portable checks of the interventions, confirmation clocks and recordings."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify
import verify_confirmation
from bsuite_audit import checked_results, manifest, read_trace
from confirmed import Chain, Clock, Fabric, Layout, Program, Sea, SeaLayout, chain_frame
from learn import simulate
from probe import Redirect


class ClockTests(unittest.TestCase):
    def test_all_chain_fields(self):
        for cue, reward in ((-1, None), (0, None), (1, None), (0, -1), (0, 1)):
            program = chain_frame(cue, reward)
            self.assertEqual((sum(b.size for b in program.boards),
                              len(program.links), len(program.base)), (12, 22, 18))
            clock = Clock(program)
            for bits in range(4096):
                history = simulate(program, bits)
                self.assertEqual(clock.run(bits), (history[-1].bits, history[7].active >> 7 & 1))

    def test_confirmation_is_addressed(self):
        circuit = Chain()
        for cue, outcome, expected in ((1, -1, 0), (-1, -1, 0), (1, 1, 0), (-1, -1, 0),
                                       (1, -1, 0), (-1, 1, 1), (1, -1, 0), (1, 1, 1)):
            self.assertEqual(circuit.choose(cue), expected)
            circuit.finish(outcome)
        self.assertEqual(circuit.bits & 0x565, 0x60)

    def test_sea_layout(self):
        for n in (2, 10, 50):
            m = n*n
            depth = m.bit_length()
            k = 1 << depth
            self.assertEqual(SeaLayout(n).inventory(), dict(
                specialists=m, sites=8*m+3+8*(k-1), ticks=13+3*depth, copies=17*m+4*k-6,
                or_cells=2*k-2, output_tick=1+3*depth, max_delay=5))

    def test_literal_reports(self):
        # All orientations of the recipient, with silent, live, redirected,
        # omitted and terminal inputs. Only the D drives move on redirection.
        for layout, guarded in ((Layout(2, "linked"), False), (SeaLayout(2), True)):
            end = layout.sites - (8 if guarded else 0)
            for state, closed, mode in product(range(256 if guarded else 64), (0, 1),
                                               ("normal", "wrong", "cut", "loss", "win")):
                fabric = Sea(2) if guarded else Fabric(2, "linked")
                fields = [(0, fabric.button), (2, fabric.closed), (4, fabric.pending)]
                if guarded:
                    fields.append((end, fabric.tentative))
                for i, (_, pair) in enumerate(fields):
                    pair.left = state >> (2*i) & 1
                    pair.right = state >> (2*i+1) & 1
                # Probe pixel 3; its neighbour 2 has the opposite exhaustion bit.
                fabric.closed.left |= (closed << 3) | ((1-closed) << 2)
                bits = sum(((p.left >> j & 1) + 2*(p.right >> j & 1)) <<
                           (addr+(2 if addr == end else 6)*j)
                           for addr, p in fields for j in range(4))
                pixel = None if mode in ("loss", "win") else 3
                flags = 7 if mode == "loss" else 0
                program = layout.frame(pixel, flags)
                base, links = list(program.base), program.links
                if mode == "wrong":
                    for t in (0, 1):
                        base[t] ^= (1 << 20) | (1 << 14)
                    fabric.closed = Redirect(fabric.closed, 1 << 2)
                if mode == "cut":
                    links = tuple(w for w in links if (w.tick, w.site) != (1, 21))
                    self.assertEqual(len(links), len(program.links)-2)
                history = simulate(Program(program.boards, tuple(base), links).check(), bits)
                taps = fabric.clock(0 if pixel is None else 1 << pixel, flags, mode == "cut")
                tick, action = layout.action
                update = tick+(8 if guarded else 6)
                observed = ((history[tick].active >> action & 1) |
                            (bool(history[1].active & ((1 << 21) | (1 << 15))) << 1) |
                            ((history[tick].active >> layout.reply[1] & 1) << 2) |
                            ((history[update].active & 1) << 3) |
                            ((history[update+2].active >> 2 & 1) << 4))
                self.assertEqual(taps, observed)
                for addr, pair in fields:
                    for j in range(4):
                        offset = addr+(2 if addr == end else 6)*j
                        self.assertEqual(history[-1].bits >> offset & 3,
                                         (pair.left >> j & 1) + 2*(pair.right >> j & 1))


class HistoryTests(unittest.TestCase):
    def test_every_intervention(self):
        data = verify.verify()
        self.assertEqual(len(data["memory_len"]), 46)
        for case in data["memory_len"]:
            self.assertEqual([k for k, r in enumerate(case["actual"], 1) if r < 0],
                             [1, 7 if case["sign"] == "+" else 9])
        sea = data["deep_sea"]
        self.assertEqual(len(sea), 295)
        self.assertEqual(sum(c["first_visit"] for c in sea), 274)
        for case in sea:
            cut = case["cut"]
            self.assertTrue(cut["same_inputs"])
            self.assertEqual((cut["linked_button"], cut["blocked_button"]), (1, 0))
            self.assertEqual(cut["blocked_first"], cut["linked_first"]+1)
            self.assertEqual(case["wrong_taps"] & 30, 30)
            self.assertEqual(case["wrong_wins"], [1]+[0]*11)
            self.assertEqual(case["changes"], 12)

    def test_every_confirmation(self):
        data = verify_confirmation.verify()
        chain, sea = data["memory_len"], data["deep_sea"]
        self.assertEqual((len(chain), len(sea)), (115, 906))
        for key, row in chain.items():
            self.assertEqual(row["replies"], 1)
            extra = {"5-7": [8, 10], "6-9": [14, 15]}.get(key.partition("-")[2], [])
            self.assertEqual(row["losses"], [1, 2]+extra)
        clean = [r for k, r in sea.items() if "-" not in k]
        self.assertEqual(sum(r["first"]-1 for r in clean), 38088)
        self.assertEqual(sum(r["changes"] for r in clean), 19044)
        for count, wins, changes, different in ((0, 12, 295, 873), (1, 3540, 0, 0),
                                                (2, 590, 1770, 30464)):
            rows = [r for k, r in sea.items() if k.endswith(f"-{count}")]
            self.assertEqual(len(rows), 295)
            self.assertEqual(sum(r["wins"] for r in rows), wins)
            self.assertEqual(sum(r["changes"] for r in rows), changes)
            self.assertEqual(sum(r["different_actions"] for r in rows), different)
            if count:
                self.assertTrue(all(r["wins"] == wins//295 for r in rows))


class IntegrityTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "Reader probe requires a C11 compiler")
    def test_reader_assignment(self):
        import stages
        results = stages.run()
        for order in ("forward", "reverse"):
            self.assertEqual(results[order+"/intact"], dict(
                answers=8, both=4, keeps=4, lost=0, misses=[], unsupported_keeps=0))
            self.assertEqual(results[order+"/printed_only"], dict(
                answers=4, both=0, keeps=2, lost=3, misses=[1, 9, 17, 25], unsupported_keeps=1))

    def test_frozen_public_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            for study, fixture in (("memory_len", "cues.txt"), ("deep_sea", "mapping.txt")):
                clone = Path(tmp, study)
                clone.mkdir()
                for name in ("inputs.sha256", "results.json", fixture):
                    shutil.copyfile(HERE.parent / study / name, clone / name)
                for name in ("inputs.sha256", "results.json", fixture):
                    path = clone / name
                    data = path.read_bytes()
                    path.write_bytes(data+b" ")
                    with self.assertRaisesRegex(ValueError, "Published"):
                        checked_results(clone)
                    path.write_bytes(data)

    def test_exactly_one_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "trial.zlib")
            data = b"first\nsecond\n"
            packed, digest = zlib.compress(data), sha256(data).hexdigest()
            for level in (0, 1, 9):
                path.write_bytes(zlib.compress(data, level))
                self.assertEqual(read_trace(path, len(data), digest), data)
            for blob in (packed[:-1], packed+b"x", packed+packed, zlib.compress(data[:-1]),
                         zlib.compress(data[::-1]), zlib.compress(data*1000)):
                path.write_bytes(blob)
                with self.assertRaises(ValueError):
                    read_trace(path, len(data), digest)

    def test_raw_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {Path(d, "1.zlib") for d in ("memory_len", "deep_sea")}
            for path in files:
                (root / path.parent).mkdir()
                (root / path).write_bytes(b"a")
            verify.inventory(root, files)
            (root / "SHA256SUMS").write_bytes(manifest(root, files))
            verify.inventory(root, files)
            for path in (root / "memory_len/extra", root / "extra.zlib"):
                path.touch()
                with self.assertRaises(ValueError):
                    verify.inventory(root, files)
                path.unlink()
            extra = root / "other"
            extra.mkdir()
            with self.assertRaises(ValueError):
                verify.inventory(root, files)
            extra.rmdir()
            (root / "SHA256SUMS").unlink()
            (root / "SHA256SUMS").symlink_to(root / "missing")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify.inventory(root, files)
            (root / "SHA256SUMS").unlink()
            (root / "SHA256SUMS").write_bytes(manifest(root, files))
            path = root / "memory_len/1.zlib"
            path.write_bytes(b"b")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify.inventory(root, files)
            path.unlink()
            with self.assertRaises(ValueError):
                verify.inventory(root, files)
            path.symlink_to(root / "deep_sea/1.zlib")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                verify.inventory(root, files)

    def test_cut_must_address_a_square(self):
        from deep_sea.replay import END, RECORD, export
        layout = Layout(2, "linked")
        trace = RECORD.pack(0, 0., 0) + RECORD.pack(END, 0., 0)
        for cut in (-1, 1, 2, 0.5, False):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                export(layout, trace, cut)
        self.assertNotEqual(export(layout, trace, 0), export(layout, trace))

    def test_reject_disabled_assertions(self):
        for script in ("verify.py", "verify_confirmation.py", "../memory_len/recount.py",
                       "../deep_sea/recount.py", "../deep_sea/transfer.py", "../deep_sea/replay.py"):
            run = subprocess.run([sys.executable, "-IBSO", HERE / script],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("require Python assertions", run.stderr)


if __name__ == "__main__":
    unittest.main()
