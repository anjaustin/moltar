"""Physical truth tables, causal controls, evidence and independent reconstruction."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare
import replay_clock
import recount
from circuit import G, OBS, READ, WIRING, Grid, Net, Program, calibration
from engines import Clock, acquire, bit, simulate
from panels import SWAP

DATA = json.loads((HERE/"results.json").read_bytes())


class PhysicalTests(unittest.TestCase):
    def test_restoring_cells_in_archived_simulator(self):
        for op, a, b, sink in product("&|^", range(2), range(2), range(2)):
            net = Net.__new__(Net)
            net.boards, net.taps = [Grid(1, 1)]*2, [(0, 0), (0, 1)]
            net.sites, net.base, net.gates, net.links = 2, [a+2*b]+[0]*7, [], []
            t, i = net.taps[net.cell(op, 0, 1)]
            p = Program(tuple(net.boards), tuple(net.base), tuple(net.links)).check()
            trace = simulate(p, sink << i)
            self.assertEqual(bit(trace[t].active, i), {"&": a & b, "|": a | b, "^": a ^ b}[op])
            self.assertFalse(trace[-1].pending)
            self.assertFalse(trace[-1].bits & (((1 << i)-1) ^ 3))

    def test_coordinate_relations_on_every_field(self):
        for s in range(512):
            for cmd, change in (((16, 0, 0), 0), ((0, 8, 0), 256),
                                ((8, 4, 2), 256), ((264, 28, 2), 0)):
                self.assertEqual(G.settle_counts(s, cmd+(0, 0, 0)), s ^ change)

    def test_teaching_never_writes_the_map(self):
        cal = calibration()
        self.assertEqual([(i, j) for _, i, _, j in cal.links],
                         [(8, 9+2*i) for i in range(1024)])
        self.assertEqual(cal.base, calibration(True).base)
        self.assertFalse(calibration(True).links)


class CausalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Net()
        cls.clock = Clock(cls.net)
        cls.start = acquire()

    def test_only_last_three_links_depend_on_the_wiring(self):
        original = self.net.frame(0, 0, 1)
        for w, perm in enumerate(WIRING):
            changed = self.net.frame(w, 0, 1)
            self.assertEqual(original.base, changed.base)
            self.assertEqual(original.links[:-3], changed.links[:-3])
            self.assertEqual(tuple(x.dest for x in changed.links[-3:]), perm)
            self.assertTrue(all(x.tick < x.later and x.later == self.net.return_tick
                                for x in changed.links[-3:]))
        taught = self.net.frame(0, 15, 1)
        self.assertEqual(original.links, taught.links)
        self.assertEqual([t for t, (a, b) in enumerate(zip(taught.base, original.base))
                          if a != b], [len(READ)])
        self.assertLess(max(t for t, _ in OBS), len(READ))
        self.assertTrue(all(i >= 9+2*1024 or i < 9 for *_, i in original.links))

    def advance(self, word, mode=None, label=0, donor=None):
        p = self.net.frame(0, label, mode, donor)
        end, taps = self.clock.run(word, p)
        actual = sum(taps[a] << x for x, a in enumerate(self.net.actual))
        actions = [i for i, a in enumerate(self.net.command) if taps[a]]
        possible = [i for i, a in enumerate(self.net.possible) if taps[a]]
        self.assertLessEqual(len(actions), 1)
        return end, (actual, actions, possible)

    def test_same_grid_and_command_different_return(self):
        word, head = self.advance(self.start, 1)
        self.assertEqual(head, (8, [0], list(range(6))))
        _, own = self.advance(word)
        _, other = self.advance(word, donor=4)
        self.assertEqual(own, (6, [1], [0, 1, 2, 3]))
        self.assertEqual(other, (6, [0], list(range(6))))

    def test_reuse_changes_first_command_on_new_board(self):
        old = self.start
        for j in range(8):
            old, out = self.advance(old, 1 if not j else None)
        self.assertEqual(out, (0, [], [0]))
        # New environment field and goal, same memory. Only the opening strobe differs.
        word = (old & ~511) | 30
        trained, a = self.advance(word, 2, 1)
        fresh, b = self.advance(word, 1, 1)
        self.assertEqual(a, (3, [1], [0]))
        self.assertEqual(b, (3, [0], list(range(6))))
        self.assertEqual(self.advance(trained)[1], (1, [], [0]))
        for step in range(2, 8):
            fresh, out = self.advance(fresh)
            self.assertEqual(bool(out[1]), step < 7)
        self.assertEqual(out, (1, [], [0]))

    def test_no_history_is_the_opening_frame(self):
        word, first = self.advance(self.start, 1)
        _, restarted = self.advance(word, 1)
        _, new = self.advance(self.start | (word & 511), 1)
        self.assertEqual(restarted, new)
        self.assertNotEqual(restarted, self.advance(word)[1])
        self.assertEqual(first[1], [0])


class EvidenceTests(unittest.TestCase):
    def test_locked_results(self):
        self.assertEqual(sha256((HERE/"inputs.sha256").read_bytes()).hexdigest(),
                         "c6a93584488b2ee8397f550e40775921b0081686a95c32f8816fca30e01b313e")
        data = (json.dumps(compare.run(), sort_keys=True, indent=2)+"\n").encode()
        self.assertEqual(sha256(data).hexdigest(),
                         "b579576d4d94ab504c3cfda9e63e49f4a5f7214df801d8ce2ed773fede9e8dd2")
        self.assertEqual(data, (HERE/"results.json").read_bytes())

    def test_reconstruct_all_traces(self):
        self.assertEqual(sum(recount.check().values()), 1837120)

    def test_native_jobs(self):
        actual = {name+".bin": sha256(job).hexdigest() for name, job in replay_clock.jobs()}
        self.assertEqual(actual, {name: h for h, name in
                                  (s.split() for s in (HERE/"jobs.sha256").read_text().splitlines())})

    def test_no_false_success_from_abstention(self):
        for row in DATA["panels"].values():
            totals = row["totals"]
            self.assertEqual(sum(row["status"].values()), totals["cases"])
            self.assertEqual(sum(row["final_assignments"].values()), totals["cases"])
            self.assertEqual(totals["probes"], 4*(totals["cases"]+totals["changes"]))
        for name, n in (("known", 8192), ("hidden", 49152)):
            row = DATA["panels"][name]
            self.assertEqual(row["status"], {"exact": n})
            self.assertEqual(row["totals"]["missing_true_final"], 0)
            self.assertLess(row["totals"]["changes"]+294, (n//16)*sum(range(16)))
        self.assertEqual(DATA["panels"]["no_map"]["status"]["exact"], 3072)
        self.assertEqual(DATA["panels"]["other"]["totals"]["false_unique_ever"], 31384)

    def test_wrong_wiring_can_still_solve(self):
        self.assertEqual(tuple(SWAP[w] for w in SWAP), tuple(range(6)))
        bad = DATA["panels"]["exchanged"]["witnesses"]["false_unique"]
        self.assertEqual(bad["wiring"], 2)
        self.assertEqual(bad["steps"][-1], [bad["goal"], 0, 1, 0])
        self.assertEqual(DATA["panels"]["exchanged"]["status"]["contradiction"], 20902)


if __name__ == "__main__":
    unittest.main()
