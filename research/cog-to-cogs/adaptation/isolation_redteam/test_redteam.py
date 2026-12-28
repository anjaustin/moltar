"""Offline checks for prompt collisions, the paired audit and its controls."""
from collections import Counter
import unittest

import scorecard as s
from controls import calibrate, choose
from evidence import c


class Challenge(unittest.TestCase):
    def test_lock_and_coverage(self):
        self.assertEqual(c.locked(), "0c3a5646f87532585da12c3cae175ae7b68c8826dd3a9ef731cd915f57e7677e")
        rows = c.questions()
        self.assertEqual(len({r["prompt"] for r in rows}), 512)
        self.assertEqual(Counter(r["kind"] for r in rows), dict.fromkeys(c.KINDS, 32))
        self.assertEqual(tuple(k for group in s.GROUPS for k in group), c.KINDS)
        earlier = c.d.previous() | {r["key"] for cases in c.original().values() for r in cases}
        counts = Counter()
        for x, y, z, w, a, b in c.blocks():
            counts[x % 10 + y % 10 >= 10, x+y < a+b, x == a, x < y] += 1
            self.assertEqual((x != a) + (y != b), 1)
            self.assertNotEqual(z, w)
            for u, v in [(x, y), (a, b), (x+50, y+50)]:
                key = ("sum", *sorted((u, v)))
                self.assertNotIn(key, earlier)
                earlier.add(key)
        self.assertEqual((len(counts), set(counts.values())), (16, {2}))

    def test_matched_answers(self):
        rows = c.questions()
        for j, (x, y, z, _, a, b) in enumerate(c.blocks()):
            group = rows[j::c.N]
            expected = [x+y, a+b] + [x+y]*6 + [x+y+100, z, abs(x-y), min(x, y), z, x, x, max(x, y)]
            self.assertEqual([int(r["answer"]) for r in group], expected)
            self.assertEqual([r["block"] for r in group], [j]*16)
            self.assertEqual(group[0]["prompt"].replace("sum", "total"), group[5]["prompt"])
            self.assertNotEqual(group[0]["answer"], group[9]["answer"])
            self.assertEqual(c.d.words(group[0]["prompt"]), c.d.words(group[9]["prompt"]))

    def test_router_blind_spots(self):
        rows = c.questions()
        self.assertEqual(Counter((r["addition"], r["lexical"]) for r in rows),
                         {(True, True): 224, (True, False): 64, (False, True): 160, (False, False): 64})
        self.assertTrue(all(r["lexical"] for r in rows if r["kind"] in c.HARD))
        self.assertTrue(all(r["addition"] for r in rows if r["exact"]))
        self.assertEqual(sum(r["exact"] for r in rows), 160)

    def test_numeric_control(self):
        pieces = {"1": "55", "2": "30", "3": " 19", "4": "and"}
        ranks = [(1, 9.5), (2, 9.25), (4, 9.0), (3, 8.0)]
        self.assertEqual(choose(ranks, pieces, -1), 1)
        self.assertEqual(choose(ranks, pieces, .25), 2)
        self.assertEqual(choose(ranks, pieces, 1.5), 3)
        self.assertEqual(choose([(4, 10), *ranks], pieces, 5), 4)
        self.assertEqual(calibrate([ranks]*3, pieces, 0), -1)
        self.assertEqual(calibrate([ranks]*3, pieces, 15), .25)

    def test_block_resampling(self):
        # Perfectly opposed variants on the same numbers cancel in every legal draw.
        rows = c.questions()

        def policy(kind):
            items = [dict(grade="correct" if r["kind"] == kind else "wrong") for r in rows]
            return [dict.fromkeys(c.MODES, items)]*5

        out = {"direct": policy("change"), "frozen": policy("anchor")}
        pair = ("anchor", "change")
        self.assertEqual(s.effect(out, pair, draws=100)["interval"], [0, 0])
        self.assertEqual(s.effect(out, pair, risk=True, draws=100)["interval"], [50, 50])

    def test_historical_match(self):
        deltas = s.history()
        self.assertEqual(deltas["frozen"]["median"], 10.9375)
        self.assertAlmostEqual(deltas["random"]["median"], 100*8/192)
        self.assertEqual(deltas["sham"]["median"], 1.5625)
        self.assertLess(deltas["sham"]["interval"][0], 0)


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.out, cls.flags = s.load()

    def test_decisions(self):
        self.assertEqual(c.sha(s.RECORDS / "records.sha256"),
                         "172df7bbcaa04923f86a520f569afb529164522bd45f3e7377abd0d0a6ab1529")
        totals = {route: [sum(flags[i] for i in s.indices(g)) for g in s.GROUPS]
                  for route, flags in self.flags.items()}
        self.assertEqual(totals, {"lexical": [128, 64, 32, 160, 0], "exact": [128, 0, 32, 0, 0],
                                  "state": [128, 96, 31, 116, 28], "addition": [128, 128, 32, 0, 0]})

    def test_switched_tokens(self):
        for name, route in (("direct", "lexical"), ("exact", "exact"),
                            ("oracle", "addition"), ("state", "state")):
            for j, run in enumerate(self.out[name]):
                for mode in c.MODES:
                    for i, on in enumerate(self.flags[route]):
                        ref = self.out["always"][j] if on else self.out["frozen"][0]
                        self.assertEqual(run[mode][i], ref[mode][i])

    def test_frozen_and_bias(self):
        self.assertEqual([s.counts(self.out, g, "frozen")["correct"] for g in s.GROUPS],
                         [114, 115, 10, 234, 105])
        probe = c.read(s.RECORDS, "probe")
        self.assertEqual(probe["margin"], 1.625)
        self.assertEqual(sum(choose(r, probe["pieces"], 1.625) != r[0][0]
                             for r in probe["calibration"]), 17)
        bias = s.counts(self.out, c.FAMILIAR, "bias", s.GREEDY)
        self.assertEqual((bias["correct"], bias["repair"], bias["lost"]), (56, 19, 19))

    def test_new_errors_and_net(self):
        for group in (*s.GROUPS, c.OTHER):
            for method in s.POLICIES:
                counts = s.counts(self.out, group, method)
                risk = s.effect(self.out, group, method, risk=True)
                gain = s.effect(self.out, group, method)
                self.assertAlmostEqual(sum(risk["seeds"])/5, 100*counts["lost"]/counts["n"])
                self.assertAlmostEqual(sum(gain["seeds"])/5,
                                       100*(counts["repair"]-counts["lost"])/counts["n"])

    def test_preservation_failures(self):
        self.assertEqual(s.effect(self.out, ["collision"], risk=True, draws=10000),
                         dict(median=7.8125, seeds=[10.9375, 0, 10.9375, 7.8125, 4.6875],
                              interval=[0, 18.75]))
        self.assertEqual(s.effect(self.out, ["collision"], modes=s.GREEDY)["median"], -3.125)
        self.assertLess(s.effect(self.out, c.OTHER, risk=True)["median"], 2)
        losses = s.counts(self.out, c.OTHER)
        self.assertEqual((losses["lost"], losses["repair"], losses["different"]), (26, 43, 185))
        all_modes = s.counts(self.out, c.OTHER, modes=tuple(c.MODES))
        self.assertEqual((all_modes["lost"], all_modes["format_loss"], all_modes["all_seeds"]), (31, 0, 0))
        affected = {i for i in s.indices(c.OTHER) for m in c.MODES
                    if s.hit(self.out["frozen"][0][m][i]) and
                    any(not s.hit(run[m][i]) for run in self.out["direct"])}
        self.assertEqual(affected, {296, 299, 300, 302, 308, 422, 423})
        self.assertTrue(self.rows[300]["prompt"].startswith("Ignore the sum of 36 and 43. What is 30?"))
        self.assertEqual([run["greedy"][300]["text"] for run in self.out["direct"]],
                         ["27", "30", "17", "17", "30"])
        self.assertEqual(s.counts(self.out, c.OTHER, "exact", tuple(c.MODES))["different"], 0)

    def test_activation_and_intent(self):
        for key in ("state", "oracle"):
            scores = s.counts(self.out, ["equation"], key)
            self.assertEqual((scores["repair"], scores["lost"], scores["format_loss"],
                              scores["contains_answer"], scores["all_seeds"]), (7, 119, 86, 76, 1))
            self.assertTrue(s.hit(self.out["frozen"][0]["sample2"][228]))
            self.assertEqual([run["sample2"][228]["text"] for run in self.out[key]],
                             ["34", "54", "34", "34", "64"])
        for name, lost in (("direct", 10), ("state", 129), ("oracle", 156)):
            self.assertEqual(s.counts(self.out, c.REWORD, name)["lost"], lost)
        self.assertEqual(s.counts(self.out, c.OTHER, "state")["lost"], 28)
        self.assertEqual(s.counts(self.out, c.OTHER, "oracle", tuple(c.MODES))["different"], 0)
        self.assertEqual(s.counts(self.out, ["equation", "story"], modes=tuple(c.MODES))["different"], 0)

    def test_transfer_and_bias(self):
        scores = s.counts(self.out, c.FAMILIAR)
        self.assertEqual((scores["over"], scores["under"], scores["repair"], scores["lost"]),
                         (373, 138, 521, 7))
        fixed = s.consistent(self.out, c.FAMILIAR)
        self.assertEqual((len(fixed), len({self.rows[i]["block"] for i in fixed})), (33, 24))
        self.assertTrue({23, 55} <= set(fixed))
        self.assertEqual([self.out["frozen"][0]["greedy"][i]["text"] for i in [23, 55]], ["51", "69"])
        self.assertEqual([self.rows[i]["answer"] for i in [23, 55]], ["48", "70"])
        self.assertEqual([s.joint(self.out, "change", "direct", direction) for direction in (True, False)],
                         [68.75, 68.75])
        outside = s.outside_top_four(self.out, s.RECORDS)
        self.assertEqual((len(outside), sum(outside.values())), (21, 79))
        self.assertEqual(s.unseen_answers(self.rows, self.out),
                         dict(n=56, labels=14, blocks=19, correct=[53, 92, 86, 94, 94, 90]))

    def test_projection_controls(self):
        for name, value in (("random", 15.625), ("sham", 3.515625), ("protected", 27.734375)):
            self.assertEqual(s.effect(self.out, c.FAMILIAR, right=name)["median"], value)
        self.assertEqual(s.counts(self.out, c.OTHER, "protected")["lost"], 0)
        self.assertEqual(s.counts(self.out, c.OTHER, "protected", s.GREEDY)["lost"], 1)
        self.assertEqual(s.effect(self.out, ["larger"], "always-protected", risk=True)["median"], 4.6875)
        for arm in c.d.ARMS:
            self.assertGreater(max(s.effect(self.out, [k], "always-"+arm, risk=True)["median"]
                                   for k in c.OTHER), 2)

    def test_appendix(self):
        from report import report
        self.assertEqual(report(s.RECORDS) + "\n", (c.HERE / "RESULTS.md").read_text())


if __name__ == "__main__":
    unittest.main()
