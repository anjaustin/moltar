"""Small offline controls. Run the full finite panels separately."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import replay_predictive as replay
import consistency
import noise
import trees


class Inventory(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.source = base / "export"
        self.destination = base / "staged"
        self.study = self.source / "research/cog-to-cogs"
        self.manifest = self.study / "predictive.sha256"
        self.paths = []
        for line in (replay.HERE / self.manifest.name).read_text().splitlines():
            _, name = line.split("  ")
            dest = self.source / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(replay.ROOT / name, dest)
            self.paths.append(dest)
        for name in (self.manifest.name, "replay_predictive.py"):
            shutil.copyfile(replay.HERE / name, self.study / name)

    def rejected(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            replay.stage(self.destination, self.source)
        self.assertFalse(self.destination.exists())

    def test_exact_staging(self):
        self.assertEqual(replay.stage(self.destination, self.source), 33)
        for name in replay.RUNS:
            folder = self.destination / "build/cog-to-cogs" / name
            lock = json.loads((folder / "lock.json").read_bytes())
            for path, digest in lock["inputs"].items():
                self.assertEqual(sha256((self.destination / path).read_bytes()).hexdigest(), digest)
            data = (folder / "results.json").read_bytes()
            self.assertEqual((folder / "replay-39.json").read_bytes(), data)
            for suffix, version in (("39", "3.9.6"), ("312", "3.12.15")):
                record = json.loads((folder / f"receipt-{suffix}.json").read_bytes())
                self.assertEqual(record["sha256"], sha256(data).hexdigest())
                self.assertEqual((record["code"], record["stderr"]), (0, ""))
                self.assertEqual(record["version"].split()[0], version)
                self.assertGreater(record["seconds"], 0)

    def test_each_input_missing_changed_or_linked(self):
        self.assertEqual(len(set(self.paths)), 33)
        for path in self.paths + [self.manifest]:
            with self.subTest(file=path.name):
                data = path.read_bytes()
                path.unlink()
                self.rejected("missing or linked")
                path.write_bytes(data + b"\n")
                self.rejected("changed")
                path.unlink()
                path.symlink_to(replay.ROOT / path.relative_to(self.source))
                self.rejected("missing or linked")
                path.unlink()
                path.write_bytes(data)

    def test_extra_records_and_code(self):
        for name, ext in product(replay.RUNS, ("py", "json")):
            path = self.study / name / ("extra." + ext)
            path.touch()
            self.rejected("unexpected")
            path.unlink()

    def test_no_optimized_replay(self):
        p = subprocess.run([sys.executable, "-IBSO", self.study / "replay_predictive.py"],
                           capture_output=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(b"usage:", p.stderr)
        self.assertEqual(p.stdout, b"")

    def test_cli_stops_before_comparison(self):
        script = self.study / "replay_predictive.py"
        self.assertEqual(subprocess.check_output([sys.executable, "-IBS", script, "--check"]),
                         b"PASS 33 predictive files\n")
        for name in replay.RUNS:
            for file in ("receipt-39.json", "receipt-312.json", "lock.json", "results.json"):
                path = self.study / name / file
                data = path.read_bytes()
                path.write_bytes(b"{}")
                p = subprocess.run([sys.executable, "-IBS", script], capture_output=True)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(b"predictive inventory: changed file:", p.stderr)
                self.assertIn(file.encode(), p.stderr)
                self.assertEqual(p.stdout, b"")
                path.write_bytes(data)


class Oracles(unittest.TestCase):
    def test_batches(self):
        for start in range(0, 64, 8):
            masks = list(trees.batch(start, 8, 6))
            for i in range(8):
                self.assertEqual(sum(((m >> i) & 1) << k for k, m in enumerate(masks)), start+i)

    def test_known_ambiguity(self):
        self.assertEqual(trees.minimum((0, 0, 0)), (1, [((0,), (0, 0))]))
        size, fits = trees.minimum((0, 1, 0))
        self.assertEqual((size, fits), (2, [((0, 1), (1, 0, -1, -1))]))
        actual = ((0, 1), (1, 0, 0, 0))
        other = trees.alternative(fits, actual)
        self.assertEqual(trees.disagree(actual, other), dict(word="00", answers=[0, 1]))

    def test_published_counterexample(self):
        example = json.loads((HERE / "trees.json").read_bytes())["binary"]["oracle"]["example"]
        labels = example["outputs_breadth_first"]
        m, fits = trees.minimum(labels)
        self.assertEqual((m, sum(m**e.count(-1) for _, e in fits)), (3, 4))
        for colors, edges in (example["circuit"], example["other"]):
            states = [0]
            for i in range(7):
                states.extend(edges[2*states[i]:2*states[i]+2])
            self.assertEqual([colors[i] for i in states], labels)
        self.assertEqual(trees.disagree(example["circuit"], example["other"]),
                         {"word": "0010", "answers": [1, 0]})

    def test_minima_against_all_small_tables(self):
        # All named 1-, 2- and 3-state binary tables; count first-visit names once.
        truth = {}
        for m in (1, 2, 3):
            for edges in product(range(m), repeat=2*m):
                states = [0]
                for k in range(3):
                    states.extend(edges[2*states[k]:2*states[k]+2])
                if list(dict.fromkeys(states)) != list(range(m)):
                    continue
                for extra in product(range(2), repeat=m-1):
                    labels = tuple(((0,) + extra)[s] for s in states)
                    truth.setdefault(labels, Counter())[m] += 1
        for labels, want in truth.items():
            m, fits = trees.minimum(labels)
            self.assertEqual(m, min(want))
            self.assertEqual(sum(m**e.count(-1) for _, e in fits), want[m])

    def test_four_port_leaf(self):
        self.assertEqual(trees.four_port((0,)*21), 1)
        self.assertEqual(trees.four_port((0,)*20 + (1,)), 3)

    def test_readback_against_direct_steps(self):
        tables = (0, 0xffffffff, 0x8B7250D1, 0x3C41DFF0)
        planes = [sum(((t >> k) & 1) << j for j, t in enumerate(tables)) for k in range(32)]
        outputs = list(noise.readback(planes, 15))
        self.assertEqual(len(outputs), 340)
        for i, word in enumerate(noise.predict.WORDS):
            for lane, table in enumerate(tables):
                q = 0
                for x in word:
                    q = noise.predict.step(table, q, x)
                self.assertEqual((outputs[i] >> lane) & 1, q & 1)

    def test_shortest_error(self):
        key = bytes(5)
        self.assertIsNone(noise.first_error(key, 0))
        self.assertEqual(noise.first_error(key, 1 << 6), "3")
        self.assertEqual(noise.first_error(key, 2 | (1 << 18)), "01")

    def test_consistency_bound(self):
        for threshold in (1, 2, 3, 4, 5):
            y = bytes([0] + [int(w.count(0) >= threshold) for w in noise.predict.WORDS])
            signatures = [y[i:i+1] + y[4*i+1:4*i+5] for i in range(85)]
            # The first possible positive for threshold five is outside the tree.
            self.assertEqual(consistency.possible(signatures), threshold in (1, 2, 5))
            value, _ = consistency.recover(signatures)
            bits = noise.predict.learner().run(y[1:])
            self.assertEqual(value, sum(b << i for i, b in enumerate(bits)))

    def test_one_lesson_neighbors(self):
        panel = json.loads((noise.STUDY / "results.json").read_bytes())["records"]
        transcripts = {}
        for name in sorted(panel):
            key = bytes.fromhex(name)
            states = [0]
            for i in range(85):
                offset = 5*states[i]+1
                states.extend(key[offset:offset+4])
            transcripts[name] = sum(key[5*q] << i for i, q in enumerate(states[1:]))
        self.assertEqual(len(set(transcripts.values())), 585)
        pairs = []
        for a, b in combinations(transcripts, 2):
            diff = transcripts[a] ^ transcripts[b]
            if not diff & (diff-1):
                pairs.append((a, b, diff.bit_length()-1))
        self.assertEqual(len(pairs), 176)
        self.assertEqual(len({t for a, b, _ in pairs for t in (a, b)}), 112)
        self.assertTrue(all(84 <= i < 340 for _, _, i in pairs))
        a, b, i = pairs[0]
        self.assertEqual(noise.predict.WORDS[i], (1, 3, 3, 1))
        self.assertEqual([transcripts[k] >> i & 1 for k in (a, b)], [1, 0])
        recount = json.loads((HERE / "consistency.json").read_bytes())
        self.assertEqual(2*len(pairs), recount["totals"]["within_bound"])
