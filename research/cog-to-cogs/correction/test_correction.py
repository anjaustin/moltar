"""Regression, intervention and independent arithmetic checks."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare as c
import recount
import routing as r

DATA = json.loads((HERE/"results.json").read_bytes())


class ReproductionTests(unittest.TestCase):
    def test_original_program(self):
        out = subprocess.check_output([sys.executable, "-IBS", HERE/"original.py"],
                                      cwd=HERE.parents[2])
        self.assertEqual(sha256(out).hexdigest(),
                         "22bbcfe0e1bb1bf87463dce284505ba15457a4fbce7ce29dd33afa5ff14836f1")

    def test_locked_comparison(self):
        self.assertEqual(sha256((HERE/"inputs.sha256").read_bytes()).hexdigest(),
                         "ad7bb69b49898608b9995921f2ab0c2ec5aa5f2c3d6b8c9de448bb6a3c6ecc7e")
        out = (json.dumps(c.analyze(), sort_keys=True, indent=2)+"\n").encode()
        self.assertEqual(sha256(out).hexdigest(),
                         "67c93855ccb5cccc729a4a5bbd660295f0603d7f68ff430afe609393a6c738ae")
        self.assertEqual(out, (HERE/"results.json").read_bytes())

    def test_recount_by_arrivals_and_partitioned_trials(self):
        self.assertEqual(recount.check(), (402653184, 378560456))


class CorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world, cls.moves = c.environment()
        cls.model, cls.stats = c.model_from_experiment(cls.world)
        cls.router = r.Router(cls.model)

    def test_supplied_periods_and_commutation(self):
        for s, p in product(c.FIELDS, range(3)):
            t = s
            for _ in range(r.PERIODS[p]):
                t = self.moves[p][t]
            self.assertEqual(t, s)
            for q in range(3):
                self.assertEqual(self.moves[q][self.moves[p][s]], self.moves[p][self.moves[q][s]])

    def test_exact_observable_state(self):
        # Alternate test: grow complete response vectors through depth three.
        sig = list(self.world.output)
        for size in (16, 169, 247, 256):
            self.assertEqual(len(set(sig)), size)
            self.assertEqual(sig[:256], sig[256:])
            sig = [(v, tuple(sig[t] for t in row)) for v, row in zip(sig, self.world.move)]
        self.assertEqual(len(set(sig)), 256)
        self.assertEqual(self.stats["partitions"], [16, 169, 247, 256])

    def test_counter_first_hits(self):
        for label in ("original", "min_total", "min_worst"):
            row = DATA["blind"][label]
            times = []
            for s in c.FIELDS:
                i, visited, rules = 0, set(), set()
                while (s, i % 16) not in visited:
                    visited.add((s, i % 16))
                    v = self.world.output[s]
                    if v not in rules:
                        rules.add(v)
                        times.append(i)
                    carry, k = i % 16, 0
                    while carry & 1:
                        k += 1
                        carry >>= 1
                    s = self.moves[row["wiring"][k]][s]
                    i += 1
                self.assertEqual(len(rules), 16)
            self.assertEqual((sum(times), max(times)), (row["total"], row["worst"]))

    def test_no_common_shortest_first_move(self):
        w = DATA["geometry"]["first_action"]["witness"]
        d = r.distances(self.world)[w["goal"]]
        options = []
        for row in w["fields"]:
            s = row["field"]
            self.assertEqual(self.world.output[s], w["current"])
            options.append({i for i, t in enumerate(self.world.move[s]) if d[t] < d[s]})
            self.assertEqual(options[-1], set(row["shortest_ports"]))
        self.assertFalse(set.intersection(*options))

    def test_required_temporary_damage(self):
        self.assertEqual(self.world.output[13], 4)
        self.assertEqual([self.world.output[s] for s in self.world.move[13]], [3, 10, 6])
        self.assertEqual(self.moves[2][13], 9)
        self.assertEqual(self.moves[2][9], 301)
        self.assertEqual(self.world.output[301], 0)

    def test_hidden_wiring_survives_all_first_observations(self):
        for w, s, cmd in product(r.UNKNOWN, c.FIELDS, range(3)):
            candidates = self.router.start(self.world.output[s], r.UNKNOWN)
            measured = self.world.output[self.world.move[s][r.WIRES[w][cmd]]]
            self.assertTrue(any(k == w and self.model.output[self.model.move[t][r.WIRES[k][cmd]]]
                                == measured for k, t in candidates))

    def test_certificate_and_counterexample_to_uniform_transfer(self):
        result = c.run(self.world, self.router, 0, 0, 0, r.UNKNOWN)
        self.assertEqual(result, c.Trial(7, "exact", (0,)))
        a, b = [], []
        fresh = c.run(self.world, self.router, 0, 21, 0, r.UNKNOWN, trace=a)
        reused = c.run(self.world, self.router, 0, 21, 0, result.remaining, trace=b)
        self.assertEqual((fresh.moves, reused.moves), (1, 2))
        self.assertEqual(a, [(0, 0, 54)])
        self.assertEqual(b, [(2, 5, 8), (2, 0, 4)])

    def test_probe_costs_and_stopping_bound(self):
        for case in DATA["routing"].values():
            self.assertEqual(sum(case["status"].values()), case["cases"])
            self.assertEqual(case["probes"], 4*(case["cases"]+case["changes_including_failures"]))
        floor = 512*sum(range(16))
        for name, copies in (("known", 1), ("tracking", 6)):
            row = DATA["routing"][name]
            self.assertEqual(row["status"], {"exact": copies*8192})
            self.assertLess(row["changes_including_failures"]+self.stats["pulses"], copies*floor)
