"""Offline checks of the matched questions, scoring and archived evidence."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recount as a
from recount import c, f
import controls


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = c.design()

    def test_frozen(self):
        self.assertEqual(c.locked(), "3d5d0eaa4ba3386bf3f443e9c46b3a479f7227a888639411c93223a44893dbaf")
        self.assertEqual(len(self.panels), 36)
        inputs = [(r["system"], r["prompt"], r["prefix"]) for rs in self.panels.values() for r in rs]
        self.assertEqual(len(inputs), 3648)
        self.assertEqual(len(set(inputs)), len(inputs))

    def test_keys(self):
        previous = {r["key"] for split in f.panels().values() for rows in split.values() for r in rows}
        keys = {int(x) for rows in self.panels.values() for r in rows
                for x in re.findall(r"\b\d{3}\b", r["prompt"])}
        self.assertEqual(len(keys), 240)
        self.assertTrue(keys.isdisjoint(previous))

    def test_references_and_stops(self):
        for rows in self.panels.values():
            for row in rows:
                text = f.target(row)
                self.assertTrue(f.grade(row, text, True)["hit"])
                self.assertFalse(f.grade(row, text, False)["hit"])
                self.assertTrue(text.startswith(row["prefix"]))

    def test_references_from_text(self):
        for name, rows in self.panels.items():
            for r in rows:
                text = r["prompt"].split("\n")[-1]
                if name in ("json/route", "json/gate", "json/one-gate"):
                    route = re.search(r"For route (\d+)", text).group(1)
                    gate = (re.search(r"Route "+route+r" uses gate (\d+)", text) or
                            re.search(r"Gate (\d+) serves route "+route, text)).group(1)
                    expected = route if name == "json/route" else gate
                else:
                    expected = controls.solve(text.replace('"', '') if r["task"] == "intent" else text)
                self.assertTrue(f.grade(r, expected, True)["hit"], text)

    def test_unchanged_transit_parser(self):
        names = ("extract/full", "unknown-time/full", "json/full", "unknown-gate/full",
                 "intent/ignore-last", "compare/number")
        rows = [r for k in names for r in self.panels[k]]
        self.assertEqual(len(rows), 576)
        self.assertTrue(all(f.grade(r, controls.solve(r["prompt"]), True)["hit"] for r in rows))

    def test_pair_layout(self):
        for name, rows in self.panels.items():
            if name.startswith("unknown-"):
                self.assertTrue(all(x == 48 for x in Counter(r["state"] for r in rows).values()))
                continue
            for i, r in enumerate(rows):
                other = rows[i^1]
                self.assertEqual(r["side"], i % 2)
                self.assertEqual((r["block"], r["alt"]), (other["block"], other["alt"]))
                self.assertEqual(r["gold"] == other["gold"],
                                 name == "json/route" and r["change"] == "owner")
                if name != "compare/number":
                    self.assertEqual(r["gold"], rows[i^2]["gold"])
                    self.assertEqual(r["block"], i//4)
                    self.assertEqual(r["alt"], bool(i & 2))

    def test_only_policy_changes(self):
        for x, y in zip(self.panels["extract/full"], self.panels["extract/plain"]):
            self.assertEqual(x["gold"], y["gold"])
            self.assertEqual(x["candidates"], y["candidates"])
            original = x["prompt"].split(" Reply UNKNOWN")[0] if x["alt"] else (
                x["prompt"].split(", UNKNOWN")[0] + ".")
            self.assertEqual(original, y["prompt"])

    def test_swaps_leave_value_order_unchanged(self):
        for key in ("extract/full", "json/full"):
            rows = self.panels[key]
            for x, y in zip(rows[::2], rows[1::2]):
                self.assertEqual(x["change"], y["change"])
                query = x["change"] == "query"
                for r in (x, y):
                    self.assertEqual(f.target(r), r["candidates"][r["position"]])
                ids = [re.findall(r"\b\d{3}\b", r["prompt"]) for r in (x,y)]
                self.assertEqual(ids[0][-1] == ids[1][-1], not query)
                self.assertEqual(ids[0][:-1] == ids[1][:-1], query)
                self.assertEqual(sorted(ids[0][:-1]), sorted(ids[1][:-1]))
                self.assertEqual(re.sub(r"\b\d{3}\b", "", x["prompt"]),
                                 re.sub(r"\b\d{3}\b", "", y["prompt"]))
                self.assertNotEqual(x["position"], y["position"])

    def test_position_and_label_balance(self):
        for key, size in (("extract/full", 3), ("json/full", 2)):
            self.assertEqual(Counter(r["position"] for r in self.panels[key]),
                             dict.fromkeys(range(size), 96//size))
        for condition in c.INTENT:
            rows = self.panels["intent/"+condition]
            self.assertEqual(Counter(r["gold"] for r in rows), dict.fromkeys(f.LABELS, 24))
            positions = [sorted(f.LABELS, key=r["prompt"].index).index(r["gold"]) for r in rows]
            self.assertEqual(Counter(positions), dict.fromkeys(range(4), 24))

    def test_supplied_prefixes(self):
        for family in ("json", "unknown-gate"):
            for mode in ("start", "fill"):
                for x, r in zip(self.panels[family+"/full"], self.panels[family+"/"+mode]):
                    self.assertEqual(x["prompt"], r["prompt"])
                    prefix = '{"route":'
                    if mode == "fill":
                        prefix += re.search(r"For route (\d+)", r["prompt"]).group(1) + ',"gate":'
                    self.assertEqual(prefix, r["prefix"])
                    self.assertFalse(f.grade(r, prefix, True)["hit"])


class Measures(unittest.TestCase):
    def test_ties(self):
        self.assertIsNone(a.winner([0, 0, -1]))
        self.assertEqual(a.winner([-1, 0, -1]), 1)

    def test_fixed_preference_cancels(self):
        rows = [c.item("", "extract", label, candidates=["07:00","12:30"])
                for label in ("07:00","12:30")]
        wins, hits, gaps = a.ranks(rows, [[-1,-6], [-1,-6]])
        self.assertEqual((wins, hits, gaps), ([0,0], [True,False], [0]))
        _, hits, gaps = a.ranks(rows, [[-1,-6], [-1,-4]])
        self.assertEqual(gaps, [1])
        self.assertEqual(a.pairs(hits), [False])

    def test_restricted_ranking_does_not_change_generation(self):
        rows = [c.item("", "extract", label, candidates=["07:00", "12:30", "UNKNOWN"])
                for label in ("07:00", "12:30")]
        scores = [[-2,-3,-1], [-3,-2,-1]]
        self.assertEqual(a.ranks(rows, scores, 2)[1], [True,True])
        self.assertEqual(a.ranks(rows, scores)[1], [False,False])
        self.assertFalse(any(f.grade(r, "UNKNOWN", True)["hit"] for r in rows))

    def test_two_way_changes(self):
        before = [dict(hit=True), dict(hit=False)]
        self.assertEqual(a.change(before, before[::-1]), (1,1))
        self.assertEqual(a.pairs(a.correct(before)), [False])

    def test_resampling_stays_within_strata(self):
        panels = {"extract/full": [dict(hit=False)]*96,
                  "extract/plain": [dict(hit=True)]*48 + [dict(hit=False)]*48}
        self.assertEqual(a.estimate(panels), (50., 50., 50.))

    def test_large_log_ratio_is_finite(self):
        self.assertAlmostEqual(a.hour_ratio([-10000., -10100., -10100., -2., -3.]), -9997.)


class Observations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels, cls.outputs, cls.scores, cls.edits = a.verify()
        cls.live = a.records(a.RECORDS)

    def test_totals(self):
        self.assertEqual(f.sha(a.RECORDS/"records.sha256"),
                         "e547a1a0dbd5064e5951b46aa9b03e3631054f1db9b5f2ed662f17dacf00332f")
        self.assertEqual(len(self.edits), 80)
        self.assertEqual(sum(map(len, self.outputs.values())) + sum(map(len, self.edits.values())), 10368)
        self.assertEqual(sum(len(v) for group in self.scores.values() for v in group), 1632)
        self.assertEqual(len(a.ledger(a.RECORDS).splitlines()), 9)

    def test_time_interventions(self):
        conditions = ["full", "plain", "one-full", "one-plain"]
        self.assertEqual([sum(a.correct(self.outputs["extract/"+k])) for k in conditions], [0,3,14,92])
        self.assertEqual(a.estimate(self.outputs), (3.125, 0., 6.25))
        self.assertTrue(all(x["text"] == "CONFLICT" for x in self.outputs["extract/full"]))
        self.assertEqual(sum(x["text"] == "HH:MM" for x,r in zip(self.outputs["extract/plain"],
                             self.panels["extract/plain"]) if r["alt"]), 47)
        self.assertEqual(sum(x["guess"] for x in self.outputs["unknown-time/plain"]), 29)

    def test_ranking_is_not_generation(self):
        for key, limit, total, tight, both, positive in [
                ("extract/full", 3, 0, 58, 14, 44),
                ("extract/plain", 3, 60, 60, 18, 47),
                ("json/full", 2, 33, 72, 26, 40),
                ("intent/ignore-last", 4, 54, 54, 12, 48)]:
            rows, scores = self.panels[key], self.scores[key]
            self.assertEqual(sum(a.ranks(rows, scores)[1]), total)
            _, hits, changes = a.ranks(rows, scores, limit)
            self.assertEqual((sum(hits), sum(a.pairs(hits))), (tight, both))
            self.assertEqual(sum(v>0 for v in changes), positive)

    def test_json_conditions(self):
        conditions = ["route", "gate", "one-gate", "full", "required", "example", "start", "fill"]
        self.assertEqual([sum(a.correct(self.outputs["json/"+k])) for k in conditions],
                         [96,79,51,0,0,0,0,14])
        for name, route, count in (("example", 12, 82), ("start", 1, 48)):
            valid = [f.json.loads(x["text"]) for x in self.outputs["json/"+name] if x["valid"]]
            self.assertEqual(Counter(x["route"] for x in valid), {route: count})
            if name == "example":
                self.assertEqual(sum(x["gate"] == 6 for x in valid), 72)

    def test_changed_menu(self):
        orig = self.outputs["intent/ignore-last"]
        rotate = self.outputs["intent/rotate"]
        self.assertEqual(sum(x["text"] != y["text"] for x,y in zip(orig,rotate)), 62)
        self.assertEqual(a.change(orig, rotate), (19,26))
        self.assertEqual(sum(x["text"] == "FARE" for x in orig), 2)

    def test_no_rewrite_recoveries(self):
        for key, hits in (("extract/full",70), ("extract/plain",131)):
            parts = [self.edits[key,"direct",s] for s in f.SEEDS]
            self.assertEqual(sum(sum(a.correct(b)) for b in parts), hits)
            self.assertFalse(any(x["hit"] for b in parts for x,r in zip(b,self.panels[key]) if r["alt"]))

    def test_first_token_and_minutes(self):
        rows = self.panels["extract/full"]
        reports = []
        for seed in f.SEEDS:
            group = self.live["starts"]["results"][str(seed)]["scores"]["extract/full"]
            baseline, edited = group[0], group[2]
            self.assertEqual(a.start_metrics(rows, baseline, baseline)[:5], [96,0,0,61,17])
            reports.append(a.completions(rows, baseline, edited, self.edits["extract/full","direct",seed]))
        self.assertEqual(list(map(sum, zip(*reports))), [480,134,70,47,17,0,66])

    def test_wrong_minute_defaults(self):
        key = "extract/full"
        rows = self.panels[key]
        self.assertFalse(any(":00" in r["prompt"] for r in rows))
        wrong, hits, prior = [], set(), set()
        for seed in f.SEEDS:
            scores = self.live["starts"]["results"][str(seed)]["scores"][key][0]["logp"]
            ranked = a.ranks(rows, scores, 3)[1]
            for i, out in enumerate(self.edits[key,"direct",seed]):
                if out["hit"]:
                    hits.add(i)
                    if ranked[i]:
                        prior.add(i)
                elif out["valid"] and out["text"].startswith(rows[i]["gold"][:2]):
                    self.assertEqual(out["text"][-3:], ":00")
                    wrong.append(i)
        self.assertEqual((len(wrong), len(set(wrong)), len(hits), len(prior)), (47,15,21,18))

    def test_prior_greedy_minute_errors(self):
        cases = f.panels()
        targets = [r["gold"] for r in cases["train"]["extract"] if r["state"] == "known"]
        self.assertEqual((len(targets), sum(t.endswith(":00") for t in targets)), (39,1))
        rows = f.evaluation(cases)
        wrong = []
        for seed in f.SEEDS:
            data = f.read(c.FIELDS/f"records/eval-extract-{seed}.jsonl")
            direct = a.grades(rows, data["ids"][0]["greedy"], data["pieces"])
            wrong.extend((r, x["text"]) for r,x in zip(rows,direct)
                         if r["task"] == "extract" and r["state"] == "known" and x["valid"]
                         and not x["hit"] and x["text"].startswith(r["gold"][:2]))
        zeros = [r for r,v in wrong if v.endswith(":00")]
        self.assertEqual((len(wrong), len(zeros), sum(":00" not in r["prompt"] for r in zeros)),
                         (46,36,32))

    def test_zero_controls(self):
        mismatched = []
        for key in c.DOSE:
            baseline = self.live["frozen"]["ids"][key]
            compared = self.live["dose-307"]["ids"][key][0]
            mismatched.extend((key,i) for i,(x,y) in enumerate(zip(baseline,compared)) if x != y)
            self.assertEqual(a.change(self.outputs[key], self.edits[key,"frozen",307]), (0,0))
        self.assertEqual(mismatched, [("extract/plain",81)])

    def test_numerical_validation(self):
        replay = a.uncached(self.live, self.panels)
        self.assertEqual(a.estimate(replay), a.estimate(self.outputs))
        changes = [a.change(self.outputs[k], replay[k]) for k in replay]
        self.assertEqual(list(map(sum, zip(*changes))), [15,17])
        self.assertEqual(sum(map(len, self.live["validation"]["differences"].values())), 122)
        for k in ("extract/full", "extract/plain", "json/full"):
            self.assertEqual(a.change(self.outputs[k], replay[k]), (0,0))

    def test_exact_appendix(self):
        output = StringIO()
        with redirect_stdout(output):
            a.render()
        self.assertEqual(output.getvalue(), (c.HERE/"RESULTS.md").read_text())


if __name__ == "__main__":
    unittest.main()
