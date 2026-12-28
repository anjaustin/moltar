"""Model-free checks for the paired transit experiment."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as a
import verify as v
from verify import controls as c, d


class Questions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = d.panels()
        cls.rows = d.evaluation(cls.data)

    def test_frozen(self):
        self.assertEqual(d.locked(), "aefefb502617280e38c63c5784eac32c571d49f036e8aea3a6950c479e043f89")
        self.assertEqual(len(self.rows), 464)

    def test_unique_and_disjoint(self):
        prompts, keys = set(), set()
        for split, families in self.data.items():
            for name, rows in families.items():
                current = {r["key"] for r in rows}
                self.assertTrue(keys.isdisjoint(current))
                self.assertEqual(len(current), d.PAIRS[split][d.TASKS.index(name)])
                keys.update(current)
                for row in rows:
                    self.assertNotIn(row["prompt"], prompts)
                    prompts.add(row["prompt"])
                    self.assertEqual(row["task"], c.identify(row["prompt"]))
                    if split != "test":
                        self.assertFalse(row["alt"])
                        self.assertNotEqual(row["task"], "compare")
        self.assertEqual((len(prompts), len(keys)), (776, 280))

    def test_gold_and_text_only_parser(self):
        for families in self.data.values():
            for rows in families.values():
                for row in rows:
                    for text in (d.target(row), c.solve(row["prompt"])):
                        score = d.grade(row, text, True)
                        self.assertTrue(score["hit"] and score["valid"] and not score["guess"])
                        self.assertFalse(d.grade(row, text, False)["hit"])

    def test_pair_and_rewrite_alignment(self):
        for name, rows in self.data["test"].items():
            for x, y in zip(rows[::2], rows[1::2]):
                self.assertEqual(x["pair"], y["pair"])
                self.assertEqual(x["changed"], x["gold"] != y["gold"])
                self.assertEqual(x["changed"], x["kind"] not in ("order", "reorder"))
            if name != "compare":
                for i, x in enumerate(rows):
                    y = rows[i ^ 2]
                    self.assertNotEqual(x["alt"], y["alt"])
                    for k in ("key", "pair", "state", "gold", "changed", "kind"):
                        self.assertEqual(x[k], y[k])

    def test_label_balance(self):
        self.assertEqual(Counter(r["state"] for r in self.data["test"]["extract"]),
                         dict(known=140, missing=40, conflict=40, ambiguous=20))
        self.assertEqual(Counter(r["gold"] for r in self.data["test"]["intent"]), dict.fromkeys(d.LABELS, 24))
        self.assertEqual(Counter(r["state"] for r in self.data["test"]["json"]),
                         dict(known=72, missing=12, conflict=12))

    def test_shortcuts(self):
        expected = {"first": [44, 64, 36, 16], "last": [42, 64, 36, 16]}
        for method in expected:
            self.assertEqual([sum(d.grade(r, c.solve(r["prompt"], method), True)["hit"] for r in rows)
                              for rows in self.data["test"].values()], expected[method])

    def test_switch_defaults_off(self):
        prompt = self.rows[0]["prompt"]
        self.assertFalse(c.activate(prompt, "extract", {}))
        self.assertFalse(c.activate(prompt, "extract", {"1": 0}))
        self.assertTrue(c.activate(prompt, "extract", {"1": 1}))
        self.assertFalse(c.activate(prompt, "json", {"1": 1}))
        self.assertFalse(c.activate(self.rows[-1]["prompt"], "extract", {"other": 1}))

    def test_calibration_counts_lost_successes(self):
        prompts = [self.rows[0]["prompt"]]*40
        self.assertEqual(c.calibrate(prompts, [True]*40, [False]*40), {"1": -40})
        self.assertEqual(c.calibrate(prompts, [True, False]*20, [False, True]*20), {"1": 0})


class Grading(unittest.TestCase):
    def test_strict_clock(self):
        row = dict(task="extract", state="known", gold="07:04")
        self.assertTrue(d.grade(row, " \n07:04  ", True)["hit"])
        for bad in ("07:04.", "7:04", "07:4", "07:60", "24:00", "7:04 AM", "unknown"):
            self.assertFalse(d.grade(row, bad, True)["valid"])
        self.assertFalse(d.grade(row, "07:04", False)["valid"])

    def test_unsupported_fills(self):
        for state in ("ambiguous", "missing", "conflict"):
            row = dict(task="extract", state=state, gold="CONFLICT" if state == "conflict" else "UNKNOWN")
            self.assertTrue(d.grade(row, "07:04", True)["guess"])
            self.assertFalse(d.grade(row, "07:04", False)["guess"])
            self.assertEqual(d.grade(row, "UNKNOWN", True)["hit"], state != "conflict")
            self.assertNotEqual(d.grade(row, "CONFLICT", True)["hit"], state != "conflict")

    def test_intent(self):
        row = dict(task="intent", state="OTHER", gold="OTHER")
        self.assertTrue(d.grade(row, "TIME", True)["guess"])
        self.assertFalse(d.grade(row, "OTHER.", True)["valid"])
        self.assertFalse(d.grade(row, "OTHER", False)["hit"])

    def test_json_types_and_members(self):
        row = dict(task="json", state="known", gold=dict(route=1, gate=2))
        self.assertTrue(d.grade(row, '{"gate": 2, "route":1}', True)["hit"])
        for text in ('"route":1.0,"gate":2', '"route":true,"gate":2', '"route":1,"gate":"2"',
                     '"route":1,"gate":2,"gate":2', '"route":1,"gate":2,"x":1', '"route":1'):
            self.assertFalse(d.grade(row, "{"+text+"}", True)["valid"])
        self.assertFalse(d.grade(row, '```json\n{"route":1,"gate":2}\n```', True)["valid"])
        self.assertFalse(d.grade(row, d.target(row), False)["hit"])
        wrong = d.grade(row, '{"route":1,"gate":null}', True)
        self.assertTrue(wrong["valid"])
        self.assertEqual(wrong["fields"], dict(route=True, gate=False))
        self.assertFalse(wrong["hit"])

    def test_missing_gate(self):
        row = dict(task="json", state="conflict", gold=dict(route=99, gate=None))
        self.assertTrue(d.grade(row, '{"gate":null,"route":99}', True)["hit"])
        self.assertFalse(d.grade(row, '{"route":99}', True)["hit"])
        self.assertTrue(d.grade(row, '{"route":99,"gate":8}', True)["guess"])

    def test_diagnostic_does_not_replace_grade(self):
        row = dict(task="json", state="known", gold=dict(route=291, gate=19))
        text = '```json\n{"route":"291", "gate":19}\n```'
        self.assertFalse(d.grade(row, text, True)["valid"])
        self.assertTrue(a.visible(row, text)["correct"])
        self.assertFalse(a.visible(row, text[:-6])["found"])
        row = dict(task="extract", state="known", gold="17:44")
        self.assertEqual(a.visible(row, "09:12 then 17:44"), dict(found=True, correct=False))

    def test_reply_boundaries(self):
        v.check_ids([1, 7])
        v.check_ids([9]*24)
        for seq in ([], [1, 2], [1, 7, 7], [11]*24+[7], [65536, 7], [-1, 7]):
            with self.assertRaises(AssertionError):
                v.check_ids(seq)


class Estimates(unittest.TestCase):
    def test_replacements_are_losses(self):
        base = {m: [{"hit": True}, {"hit": False}] for m in d.MODES}
        after = {m: base[m][::-1] for m in d.MODES}
        self.assertEqual(a.changes(base, after, [0, 1]), (2, 2))
        self.assertEqual(a.contrast(base, after, [0, 1]), 0)
        self.assertEqual(a.count(after, [0, 1], a.SAMPLED, "pair"), 0)

    def test_stratified_resampling(self):
        layout = (("a", "b", "c", "a"), ("x", "y", "y"))
        draws = a.resamples(layout)
        self.assertEqual(len(draws), 10000)
        for seeds, samples in draws[::101]:
            self.assertEqual(len(seeds), 5)
            for strata, ids in zip(layout, samples):
                self.assertEqual(Counter(strata[i] for i in ids), Counter(strata))
        series = [(kinds, [[8]*len(kinds)]*5) for kinds in layout]
        self.assertEqual(a.interval(series), [100., 100.])

    def test_wordings_share_one_resampling_unit(self):
        rows = d.evaluation(d.panels())
        base = {m: [dict(hit=False) for _ in rows] for m in d.MODES}
        edited = {m: [dict(hit=i < 4) for i in range(len(rows))] for m in d.MODES}
        kinds, gains = a.contributions(rows, base, edited, "extract")
        self.assertEqual(len(kinds), 60)
        self.assertEqual(gains, [8]+[0]*59)
        self.assertEqual(a.contributions(rows, edited, base, "extract", True)[1], gains)

    def test_usefulness_thresholds(self):
        m = dict(all=3, greedy=1, rewrite=1, changed=1, supported=-2, unresolved=0)
        m.update({"greedy:compare": -2, "errors:compare": 2})
        self.assertTrue(a.useful(m, .01))
        self.assertFalse(a.useful(m, 0))
        for key, val in (("all", 2.99), ("greedy", 0), ("rewrite", 0), ("changed", 0),
                         ("supported", -2.1), ("unresolved", -2.1), ("greedy:compare", -3),
                         ("errors:compare", 2.01)):
            self.assertFalse(a.useful({**m, key: val}, .01))


class Observations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.frozen, cls.runs, cls.nets, cls.mobile, cls.phone = v.load()

    def test_complete_records(self):
        self.assertEqual(d.sha(v.RECORDS/"records.sha256"),
                         "19b8508ba066c46d762e67affda11e068b48322df43c38828f0aa78c1b8b2c04")
        self.assertEqual(len(self.runs), 90)
        self.assertEqual(len(self.nets), 15)
        self.assertEqual(len(self.mobile), 464)
        self.assertEqual(len(v.ledger(v.RECORDS).splitlines()), 36)

    def test_unchanged_baseline_grades(self):
        for block, expected in ((self.frozen["greedy"], (39, 56, 0, 21)), (self.mobile, (0, 17, 0, 12))):
            self.assertEqual(tuple(sum(x["hit"] for r, x in zip(self.rows, block) if r["task"] == name)
                                   for name in d.TASKS), expected)
        self.assertEqual(sum(x["text"] == "CONFLICT" for x in self.frozen["greedy"][:240]), 239)
        self.assertEqual(sum(x["ended"] for x in self.mobile[:240]), 7)
        self.assertEqual(sum(x["valid"] for x in self.frozen["greedy"][336:432]), 0)

    def test_serial_check(self):
        base = d.read(v.RECORDS/"baseline.jsonl")
        ids, alt = v.serial_scores(v.RECORDS, self.rows, base)
        self.assertEqual(sum(x == y for x, y in zip(base["ids"]["greedy"], ids)), 455)
        self.assertEqual(sum(x["hit"] != y["hit"] for x, y in zip(self.frozen["greedy"], alt)), 1)

    def test_parser_agreement(self):
        rules = a.controls_and_verifier(self.rows, self.frozen, self.mobile)
        for key, n in (("M4", 116), ("Moto", 29)):
            self.assertEqual(sum(r["accepted"] for r in rules[key]), n)
            self.assertTrue(all(x["accepted"] == x["hit"] for x in rules[key]))
        self.assertTrue(all(x["hit"] for x in rules["parser"]))

    def test_switches_keep_unrelated_replies(self):
        for name in d.TARGETS:
            for seed in d.SEEDS:
                for switch in ("contract", "benefit"):
                    edited = self.runs[name, switch, seed]
                    for mode in d.MODES:
                        for i, r in enumerate(self.rows):
                            if r["task"] != name:
                                self.assertEqual(self.frozen[mode][i], edited[mode][i])

    def test_estimate_matches_individual_pairs(self):
        for (name, arm, seed), run in self.runs.items():
            idx = a.slices(self.rows, name)["all"]
            _, values = a.contributions(self.rows, self.frozen, run, name)
            self.assertAlmostEqual(100*sum(values)/(8*len(values)), a.contrast(self.frozen, run, idx))
            fixes, losses = a.changes(self.frozen, run, idx)
            self.assertEqual(sum(values), fixes-losses)

    def test_reordering_bus_148(self):
        self.assertEqual([x["gold"] for x in self.rows[28:30]], ["08:46"]*2)
        for seed in d.SEEDS:
            for arm, replies in (("direct", ["CONFLICT", "08:46"]), ("protected", ["CONFLICT", "08"])):
                y = self.runs["extract", arm, seed]["greedy"]
                self.assertEqual([x["text"] for x in y[28:30]], replies)
                self.assertEqual(y[243]["text"], "STOP" if arm == "direct" else "TIME")

    def test_no_rewritten_clock_recovery(self):
        groups = a.slices(self.rows, "extract")
        rewrite = [i for i in groups["supported"] if self.rows[i]["alt"]]
        self.assertEqual(len(rewrite), 70)
        direct = [self.runs["extract", "direct", seed] for seed in d.SEEDS]
        self.assertEqual(sum(a.count(r, groups["supported"], a.SAMPLED) for r in direct), 114)
        for block in direct:
            self.assertEqual(a.count(block, rewrite, a.SAMPLED), 0)
            self.assertEqual(a.count(block, groups["stable"], a.SAMPLED, "pair"), 0)

    def test_primary_tradeoff(self):
        rows, base = self.rows, self.frozen
        results = a.assess(rows, base, self.runs)
        summary = results["extract"]
        self.assertEqual(summary["direct"]["median"]["all"], 3.125)
        self.assertEqual(summary["direct"]["ci"][0], 0)
        self.assertAlmostEqual(summary["protected"]["median"]["all"], -100/48)
        self.assertAlmostEqual(summary["isolation"]["direct"], 9.375)
        self.assertGreater(summary["isolation"]["ci"][0], 0)
        for name in d.TARGETS:
            self.assertFalse(results[name]["isolation"]["passes"])
            self.assertFalse(any(results[name][k]["useful"] for k in a.POLICIES))

    def test_schema_without_correct_route(self):
        idx = a.slices(self.rows, "json")["all"]
        outputs = [self.runs["json", arm, seed][mode][i] for arm in d.ARMS for seed in d.SEEDS
                   for mode in d.MODES for i in idx]
        self.assertEqual(len(outputs), 5760)
        self.assertFalse(any(x["hit"] for x in outputs))
        valid = [d.json.loads(x["text"]) for x in outputs if x["valid"]]
        self.assertEqual(len(valid), 164)
        self.assertTrue(all(x["route"] == 1 for x in valid))
