"""Model-free checks for skill isolation, scoring and paired inference."""
from collections import Counter
from copy import deepcopy
import unittest

import analyze as a
import tables
import verify as v
from design import ARMS, MODES, SEEDS, SKILLS

d = a.d


class Design(unittest.TestCase):
    def test_lock_and_pairs(self):
        self.assertEqual(d.locked(), "1f76a99d23beb9fd6b2f6cf1a90d58ec03c87952c469eb2ba55015e13aedf670")
        seen = d.previous()
        data = d.panels(dict.fromkeys(SKILLS, (0, 1)))
        self.assertEqual(sum(map(len, data.values())), 608)
        self.assertEqual(len(d.evaluation(data)), 288)
        for split, rows in data.items():
            sizes = d.SPLITS[split][1]
            counts = Counter()
            for x, y in zip(rows[::2], rows[1::2]):
                for key in ("change", "reverse", "family", "version"):
                    self.assertEqual(x[key], y[key])
                self.assertEqual(x["answer"] != y["answer"], x["change"])
                keys = {x["key"], y["key"]}
                self.assertTrue(keys.isdisjoint(seen))
                seen.update(keys)
                counts[x["family"], x["change"], x["reverse"]] += 1
            self.assertEqual(len(counts), 4*len(sizes))
            for (family, _, _), count in counts.items():
                self.assertEqual(4*count, sizes[family])

    def test_prompts_and_answers(self):
        for version in range(4):
            data = d.panels(dict.fromkeys(SKILLS, (version, version)))
            for rows in data.values():
                for row in rows:
                    a1, b1, c1, _ = row["fields"]
                    op = min if row["reverse"] else max
                    gold = {"sum": a1 + b1, "bind": c1, "copy": a1, "compare": op(a1, b1)}
                    self.assertEqual(int(row["answer"]), gold[row["family"]])
                for x, y in zip(rows[::2], rows[1::2]):
                    left, right = x["prompt"].split(), y["prompt"].split()
                    self.assertEqual(len(left), len(right))
                    self.assertEqual(sum(u != w for u, w in zip(left, right)), 1)

    def test_monitor_balance(self):
        data = d.panels(dict.fromkeys(SKILLS, (0, 1)))
        self.assertTrue(all(r["family"] != "compare" for r in data["profile"]))
        self.assertEqual(Counter(r["version"] for r in data["monitor"] if r["family"] == "copy"),
                         {0: 24, 1: 24})
        counts = Counter((r["change"], r["reverse"], r["fields"].index(int(r["answer"])))
                         for r in data["monitor"] if r["family"] == "compare")
        self.assertEqual((len(counts), set(counts.values())), (8, {6}))

    def test_router_ignores_numbers_and_answers(self):
        data = d.panels({"bind": (3, 1), "sum": (2, 3)})
        rows = d.evaluation(data)
        prompts = [r["prompt"] for r in rows]
        profile = [{k: x[k] for k in ("prompt", "family")} for x in data["profile"]]
        routes = d.route(profile, prompts)
        self.assertEqual(routes, d.route(profile, [s + " 42" for s in prompts]))
        self.assertEqual(routes, [r["family"] if r["split"] == "same" else "off" for r in rows])

    def test_screen_ties(self):
        counts = [dict.fromkeys(SKILLS, {"hits": hits, "mixed": mixed})
                  for hits, mixed in ((21, 30), (19, 3), (19, 4), (19, 4))]
        self.assertEqual(d.choose(counts), dict.fromkeys(SKILLS, [2, 3]))


class Estimators(unittest.TestCase):
    def setUp(self):
        self.rows = d.evaluation(d.panels(dict.fromkeys(SKILLS, (0, 1))))

        def policy(rule):
            return {mode: [dict(grade="correct" if rule(r) else "wrong") for r in self.rows]
                    for mode in MODES}
        self.out = {"frozen": policy(lambda r: True)}
        for seed in SEEDS:
            self.out[f"bind.{seed}.direct"] = policy(lambda r: r["family"] != "copy")
            self.out[f"bind.{seed}.protected"] = policy(lambda r: r["i"] % 2 == 1)
            self.out[f"bind.{seed}.sham"] = policy(lambda r: r["i"] % 2 == 0)

    def test_families_weighted_equally(self):
        # Losing all 48 copies and none of the 96 sums costs 50 points.
        delta = a.contrast(self.rows, self.out, "bind", "direct", "frozen", ("copy", "sum"),
                           metric="risk", draws=100)
        self.assertEqual(delta["interval"], [50, 50])
        self.assertEqual(delta["seeds"], [50]*5)

    def test_pair_preserving_bootstrap(self):
        delta = a.contrast(self.rows, self.out, "bind", "protected", "sham", SKILLS, draws=100)
        self.assertEqual(delta["interval"], [0, 0])
        delta = a.contrast(self.rows, self.out, "bind", "protected", "frozen", ["bind"],
                           metric="changed", draws=100)
        self.assertEqual(delta["interval"], [-100, -100])

    def test_new_errors_exclude_repairs(self):
        self.out["frozen"] = self.out["bind.211.sham"]
        args = (self.rows, self.out, "bind", "protected", "frozen", ["sum"])
        self.assertEqual(a.contrast(*args)["median"], 0)
        self.assertEqual(a.contrast(*args, metric="risk")["median"], 50)

    def test_switch_is_by_prompt(self):
        frozen = self.out["frozen"]
        edit = self.out["bind.211.sham"]
        routes = ["off", "bind", "bind", "sum"] * 72
        actual = v.combine(routes, frozen, {"bind": edit})
        for mode in MODES:
            self.assertEqual([x["grade"] for x in actual[mode]],
                             ["correct", "wrong", "correct", "correct"] * 72)

    def test_preservation_and_gain_are_separate(self):
        # Construct a perfect assignment repair, then introduce a regression on
        # the comparison monitor, which is outside the primary contrast.
        def passes(*families):
            return {m: [dict(grade="correct" if r["family"] in families else "wrong")
                        for r in self.rows] for m in MODES}
        self.out["frozen"] = passes("copy", "sum", "compare")
        for seed in SEEDS:
            for arm in ("direct", "sham"):
                self.out[f"bind.{seed}.{arm}"] = passes("bind", "compare")
            self.out[f"bind.{seed}.protected"] = passes(*SKILLS, *d.KEEP)
        self.assertTrue(a.decision(self.rows, self.out, "bind")["passed"])
        for seed in SEEDS:
            self.out[f"bind.{seed}.protected"] = passes(*SKILLS, "copy")
        failed = a.decision(self.rows, self.out, "bind")
        self.assertEqual(failed["reduction"]["median"], 100)
        self.assertFalse(failed["passed"])

    def test_paraphrase_required(self):
        # Getting the entire original wording right cannot compensate for
        # leaving the other wording at baseline.
        for policy in self.out.values():
            for answers in policy.values():
                for row, reply in zip(self.rows, answers):
                    fix = policy is not self.out["frozen"] and row["split"] == "same"
                    reply["grade"] = "correct" if fix or row["family"] != "bind" else "wrong"
        result = a.utility(self.rows, self.out, "bind", "protected", draws=100)
        self.assertEqual(result["gain"]["interval"], [50, 50])
        self.assertEqual(result["reword"], 0)
        self.assertFalse(result["passed"])


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.out, cls.logs = v.load()

    def test_physical_runs(self):
        self.assertEqual(v.sha(v.RECORDS / "records.sha256"),
                         "7847b109e2886b8197588509cfdb07a2a0da02e53f7c8013a2c6090798e771e0")
        total = sum(self.logs.values(), Counter())
        self.assertEqual((total["correct"], total["mixed"], total["nonzero"]), (5684, 660, 440))
        self.assertEqual((len(self.logs), len(self.rows)), (40, 288))
        self.assertEqual(set(self.logs), {f"{k}.{s}.{arm}" for k in SKILLS for s in SEEDS for arm in ARMS})
        self.assertEqual(len(self.out), 66)  # 40 fits, 25 routed policies and frozen
        self.assertEqual(sum(len(block) for name in [*self.logs, "frozen"]
                             for block in self.out[name].values()), 35424)
        groups = a.assignment_rewards(v.RECORDS)
        for arm, pair in groups.items():
            self.assertEqual([sum(c.values()) for c in pair], [160, 160])
            total = sum((self.logs[f"bind.{seed}.{arm}"] for seed in SEEDS), Counter())
            self.assertEqual(sum(c[k] for c in pair for k in range(1, 4)), total["mixed"])
            self.assertEqual(sum(k*n for c in pair for k, n in c.items()), total["correct"])

    def test_reject_tampering(self):
        source = v.load_json(v.RECORDS, "train-bind-211")
        prompts = d.training(d.panels(v.load_json(v.RECORDS, "screen")["versions"]), "bind")
        for field, value in (("hits", [5]*4), ("i", [0]*4), ("gradient", float("nan")), ("norm", 1)):
            altered = deepcopy(source)
            altered["steps"][1][0][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                v.prior.check_training(prompts, altered, 211)

    def test_setup(self):
        self.assertEqual(v.load_json(v.RECORDS, "screen")["versions"], {"bind": [3, 1], "sum": [2, 3]})
        maps = v.check_maps(v.RECORDS)["maps"]
        self.assertEqual(len({m["projection"] for m in maps.values()}), 19)
        for target in SKILLS:
            cap = maps[f"{target}.211.protected"]["capture"]
            self.assertTrue(.05 < cap[target] < .07)
            self.assertTrue(all(cap[k] < .003 for k in a.protected(target)))
            self.assertGreater(maps[f"{target}.211.direct"]["capture"][target], .99)

    def test_frozen(self):
        for k, sampled, greedy in (("bind", 96, 48), ("sum", 132, 67), ("copy", 74, 41), ("compare", 62, 31)):
            for is_greedy, expected in enumerate((sampled, greedy)):
                c = a.counts(self.rows, self.out, "bind", "frozen", k, bool(is_greedy))
                self.assertEqual(c["correct"], expected)
                if k == "bind":
                    self.assertEqual(c["first"], c["n"])

    def test_first_seed_live_hash(self):
        self.assertEqual(v.load_json(v.RECORDS, "switches")["token_hash"],
                         "d1d0ab8c26de6ff4cdd4e9a016f967a9804a036dbe13d8d94dfb4c6b31472d00")

    def test_routing(self):
        for seed in SEEDS:
            for target in SKILLS:
                for arm in ("direct", "protected"):
                    active = a.run(self.out, target, seed, arm)
                    routed = a.run(self.out, target, seed, "switch-" + arm)
                    for m in MODES:
                        for i, row in enumerate(self.rows):
                            on = row["family"] == target and row["split"] == "same"
                            expected = active if on else self.out["frozen"]
                            self.assertEqual(routed[m][i], expected[m][i])
                            if on and arm == "direct":
                                self.assertEqual(self.out[f"both.{seed}"][m][i], active[m][i])

    def test_new_errors_vs_pooled_counts(self):
        for target in SKILLS:
            for arm in a.POLICIES:
                for family in (*SKILLS, *d.KEEP):
                    result = a.contrast(self.rows, self.out, target, arm, "frozen", [family], metric="risk")
                    totals = a.counts(self.rows, self.out, target, arm, family)
                    self.assertAlmostEqual(sum(result["seeds"])/len(SEEDS), 100*totals["lost"]/totals["n"])
                    self.assertEqual(totals["correct"] + totals["wrong"] + totals["invalid"] +
                                     totals["limit"], totals["n"])

    def test_results_document(self):
        self.assertEqual(tables.appendix(v.RECORDS) + "\n", (d.HERE / "RESULTS.md").read_text())

    def test_primary_and_reverse(self):
        primary = a.decision(self.rows, self.out, "bind")
        self.assertAlmostEqual(primary["reduction"]["median"], 2.34375)
        self.assertEqual(primary["reduction"]["interval"][0], 0)
        self.assertAlmostEqual(primary["reduction"]["interval"][1], 71.61458333333333)
        self.assertFalse(primary["passed"])
        for greedy in (False, True):
            scores = a.counts(self.rows, self.out, "bind", "protected", "bind", greedy)
            self.assertEqual((scores["different"], scores["right_second"]), (0, 0))
        reverse = a.decision(self.rows, self.out, "sum")
        self.assertFalse(reverse["passed"])
        self.assertLess(reverse["reduction"]["interval"][0], 0)
        edit = a.utility(self.rows, self.out, "sum", "protected")
        self.assertEqual(edit["gain"]["median"], 4.6875)
        self.assertEqual(edit["gain"]["interval"], [1.5625, 9.375])
        self.assertAlmostEqual(edit["guard"]["copy"]["risk"], 100*2/96)
        self.assertFalse(edit["passed"])

    def test_switched_addition(self):
        edit = a.utility(self.rows, self.out, "sum", "switch-direct")
        self.assertEqual(edit["gain"]["median"], 10.9375)
        self.assertEqual(edit["gain"]["interval"], [4.6875, 18.75])
        self.assertEqual((edit["same"], edit["reword"], edit["passed"]), (21.875, 0, False))
        for greedy, expected in ((True, (54, 1)), (False, (112, 0))):
            scores = a.counts(self.rows, self.out, "sum", "switch-direct", "sum", greedy)
            self.assertEqual((scores["repair"], scores["lost"]), expected)
        consistent = [i for i, r in enumerate(self.rows) if r["family"] == "sum" and all(
            self.out["frozen"][m][i]["grade"] == "wrong" and
            self.out[f"sum.{seed}.switch-direct"][m][i]["grade"] == "correct"
            for seed in SEEDS for m in MODES)]
        self.assertEqual(consistent, [57, 58, 59, 64, 65, 76, 83, 84, 85])

    def test_format_failures(self):
        grades = Counter(x["grade"] for key in ["frozen", *self.logs]
                         for block in self.out[key].values() for x in block)
        self.assertEqual(grades, {"correct": 21299, "wrong": 10933, "limit": 2558, "invalid": 634})
        for arm in ["direct", "sham"]:
            broken = self.out[f"bind.223.{arm}"]
            self.assertTrue(all(x["grade"] in ("limit", "invalid") for b in broken.values() for x in b))
        losses = a.counts(self.rows, self.out, "sum", "direct", "sum", split="reword")
        self.assertEqual((losses["lost"], losses["format_loss"]), (194, 161))


if __name__ == "__main__":
    unittest.main()
