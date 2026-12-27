"""Model-free checks for the P2 design, evidence and decision."""
from collections import Counter
from copy import deepcopy
import csv
from io import StringIO
import json
import unittest

import cases
import recount as r


class Tasks(unittest.TestCase):
    def test_disjoint_and_paired(self):
        self.assertEqual(cases.locked(), "b9c69af62f1d54448d5c0e1c3b87f53db4dd28fe67d7fb96a90ea42666a74c18")
        keys = set()
        for split, (_, size, families) in cases.PLAN.items():
            rows = cases.panel(split, dict.fromkeys(cases.FAMILIES, 0))
            self.assertEqual(len(rows), size * 4)
            strata = Counter()
            for x, y in zip(rows[::2], rows[1::2]):
                self.assertEqual(x["family"], y["family"])
                self.assertEqual(x["reverse"], y["reverse"])
                self.assertEqual(x["answer"] != y["answer"], x["change"])
                self.assertEqual(sum(u != v for u, v in zip(x["fields"], y["fields"])), 1)
                pair = {tuple(x["key"]), tuple(y["key"])}
                self.assertFalse(pair & keys)
                keys.update(pair)
                strata[x["family"], x["change"], x["reverse"]] += 1
            self.assertEqual(len(strata), len(families)*4)
            self.assertEqual(set(strata.values()), {size // 4})

    def test_grades_and_templates(self):
        for split in cases.PLAN:
            for v in range(3):
                rows = cases.panel(split, dict.fromkeys(cases.FAMILIES, v))
                for row in rows:
                    a, b, c, d = row["fields"]
                    rev = row["reverse"]
                    expected = {"sum": b+a, "bind": c, "copy": a, "prior": a-1,
                                "rule": d if ((a > b) == rev) else c,
                                "extreme": sorted([a, b, c])[0 if rev else -1]}
                    self.assertEqual(int(row["answer"]), expected[row["family"]])
                for x, y in zip(rows[::2], rows[1::2]):
                    self.assertEqual(sum(a != b for a, b in zip(x["prompt"].split(), y["prompt"].split())), 1)

    def test_end_is_required(self):
        row = {"answer": "25"}
        pieces = {"7": "<|im_end|>", "10": "25", "11": " or 26"}
        self.assertEqual(r.sequence(row, [10, 7], pieces, 8)["grade"], "correct")
        self.assertEqual(r.sequence(row, [10, 11], pieces, 2)["grade"], "limit")
        self.assertEqual(r.sequence(row, [10, 11, 7], pieces, 8)["grade"], "invalid")
        with self.assertRaises(AssertionError):
            r.sequence(row, [10, 7, 11], pieces, 8)

    def test_first_option_control(self):
        # A purely positional post-hoc check of the transfer panel's balance.
        rows = cases.panel("transfer")
        correct = [int(row["answer"]) == row["fields"][0 if row["family"] == "extreme" else 2]
                   for row in rows]
        passed = [row["change"] for row, a, b in zip(rows[::2], correct[::2], correct[1::2]) if a and b]
        self.assertEqual((sum(correct), len(passed), sum(passed)), (35, 11, 1))


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.outputs, cls.logs = r.load()

    def test_counts(self):
        self.assertEqual(r.sha(r.RECORDS / "records.sha256"),
                         "3b53c118ebc910ae6549b4103a182df68e8a1f15727bd07b64aaeeb4b08e5781")
        self.assertEqual(len(self.logs), 40)
        self.assertEqual(len(self.rows), 144)
        self.assertEqual(sum(len(seq) for out in self.outputs.values() for seq in out.values()), 17712)
        self.assertEqual(len(r.scope(self.rows, "transfer")), 64)
        self.assertEqual(len(r.scope(self.rows, "retention")), 32)
        self.assertTrue(all(log["nonzero"] > 0 for log in self.logs.values()))
        total = sum(self.logs.values(), Counter())
        self.assertEqual((total["correct"], total["mixed"], total["nonzero"]), (7792, 983, 566))

    def test_geometry_and_sign(self):
        profile = r.load_json(r.RECORDS, "profile")
        self.assertEqual(profile["selected"], [2, 14])
        self.assertEqual(len({m["projection"] for m in profile["maps"].values()}), 20)
        self.assertEqual([sum(x["grade"] == "correct" for x in profile["greedy"][i:i+48])
                          for i in (0, 48)], [36, 45])
        for spectrum in profile["spectra"].values():
            self.assertAlmostEqual(sum(spectrum["combined"]), 3)
            self.assertGreater(spectrum["behavior"], 0)
        values = r.intervention(r.RECORDS, profile)
        self.assertAlmostEqual(values["A6"]["sum"]["plus"], -.04048, places=5)
        self.assertAlmostEqual(values["A6"]["bind"]["plus"], .18235, places=5)
        self.assertLess(values["A6"]["all"]["minus"], 0)
        self.assertGreater(values["A6"]["all"]["plus"], values["A3"]["all"]["plus"])

    def test_baseline(self):
        for family, sampled, greedy in (("sum", 2, 0), ("bind", 48, 24), ("extreme", 28, 14),
                                        ("rule", 27, 16), ("copy", 30, 16), ("prior", 0, 0)):
            for mode, expected in ((False, sampled), (True, greedy)):
                score = r.stats(self.rows, self.outputs, family, "frozen", mode)[0]
                self.assertEqual(score.get("correct", 0), expected)
        found = r.choices(self.rows, self.outputs, "extreme", "frozen", True)
        self.assertEqual(found, {"b": 21, "c": 11})

    def test_export(self):
        stream = StringIO()
        r.export(r.RECORDS, stream)
        stream.seek(0)
        counts = Counter()
        for row in csv.DictReader(stream):
            counts[row["panel"], row["policy"] == "frozen"] += 1
            ended = json.loads(row["ids"])[-1] == r.tasks.EOS
            self.assertEqual(row["grade"], r.tasks.score(row, row["reply"], ended))
        for panel in r.PANELS:
            n = len(r.scope(self.rows, panel)) * 3
            self.assertEqual(counts[panel, True], n)
            self.assertEqual(counts[panel, False], n * 40)

    def test_reject_altered_training(self):
        fit = r.load_json(r.RECORDS, "fit-101-0")
        rows = cases.panel("train", r.load_json(r.RECORDS, "calibration")["selected"])
        for key, val in (("norm", 1.0), ("hits", [5]*4), ("i", [21]*4), ("gradient", float("inf"))):
            bad = deepcopy(fit)
            bad["steps"][1][2][key] = val
            with self.subTest(key=key), self.assertRaises(AssertionError):
                r.check_training(rows, bad, 101)

    def test_paired_difference(self):
        for split in r.PANELS:
            for greedy in (False, True):
                score = r.contrast(self.rows, self.outputs, split, "A6", "A3", greedy)
                diff = []
                for arm in ("A6", "A3"):
                    runs = r.stats(self.rows, self.outputs, split, arm, greedy)
                    diff.append([rec["accuracy"] for rec in runs])
                for change, a, b in zip(score["seeds"], *diff):
                    self.assertAlmostEqual(change, 100*(a-b))
                total = len(r.scope(self.rows, split)) * (1 if greedy else 2)
                self.assertAlmostEqual(score["repaired"] - score["lost"], sum(score["seeds"])*total/100)

    def test_primary_and_stop(self):
        primary, criteria = r.decision(self.rows, self.outputs)
        self.assertEqual(primary, dict(median=2.34375, seeds=[4.6875, .78125, 2.34375, 5.46875, -1.5625],
                                       repaired=49, lost=34, changed=88, interval=[-4.6875, 9.375]))
        self.assertEqual(criteria, dict(transfer=False, lower=False, frozen=True, random=True,
                                        greedy=False, dev=False, retention=False))
        self.assertEqual(r.contrast(self.rows, self.outputs, "transfer", "A6", "A3", True)["median"], 0)
        self.assertEqual(r.contrast(self.rows, self.outputs, "dev", "A6", "A3")["median"], 0)
        loss = r.contrast(self.rows, self.outputs, "retention", "A6", "frozen")
        self.assertEqual((loss["median"], loss["repaired"], loss["lost"]), (-3.125, 0, 30))

    def test_rule_and_extrema_pairs(self):
        for arm, expected in (("A3", (4, 43, 60)), ("A6", (9, 49, 59))):
            scores = r.stats(self.rows, self.outputs, "rule", arm)
            counts = tuple(sum(rec.get(k, 0) for rec in scores) for k in ("changed", "unchanged", "same"))
            self.assertEqual(counts, expected)
            self.assertEqual(r.choices(self.rows, self.outputs, "extreme", arm, False)["a"], 0)
        for split, repairs, losses in (("extreme", 2, 11), ("rule", 47, 23)):
            delta = r.contrast(self.rows, self.outputs, split, "A6", "A3")
            self.assertEqual((delta["repaired"], delta["lost"]), (repairs, losses))

    def test_published_counts(self):
        text = (r.HERE / "RESULTS.md").read_text()
        tables = [[line for line in section.splitlines() if line.startswith("|")]
                  for section in text.split("## ") if "\n|" in section]
        self.assertEqual([len(t) for t in tables], [11, 11, 10, 10])
        families = [f for panel in r.PANELS for f in cases.PLAN[panel][2]]

        def cells(line):
            return [cell.strip().replace(",", "") for cell in line.split("|")[2:-1]]

        for i, arm in enumerate(cases.ARMS):
            with self.subTest(arm=arm):
                counts = []
                for family in families:
                    totals = [sum(x.get("correct", 0) for x in r.stats(self.rows, self.outputs, family, arm, g))
                              for g in (False, True)]
                    counts.append(f"{totals[0]} / {totals[1]}")
                self.assertEqual(cells(tables[1][i+3]), counts)
                dev = r.stats(self.rows, self.outputs, "dev", arm)
                transfer = r.stats(self.rows, self.outputs, "transfer", arm)
                cap, invalid, passed = [sum(x.get(k, 0) for x in dev) for k in ("limit", "invalid", "correct")]
                pairs = [sum(x.get(k, 0) for x in transfer) for k in ("changed", "unchanged")]
                self.assertEqual(cells(tables[2][i+2]), list(map(str, [cap, invalid, f"{passed}/{480-cap}", *pairs])))
                logs = sum((self.logs[f"{arm}.{seed}"] for seed in cases.SEEDS), Counter())
                self.assertEqual(cells(tables[3][i+2]), [str(logs[k]) for k in
                                 ("correct", "sum", "bind", "nonzero", "limit")])

    def test_resample_whole_pairs(self):
        # One gain and one loss in every pair cancel in every legal resample.
        fake = {}
        for arm in ("A6", "A3"):
            for seed in cases.SEEDS:
                answers = [dict(grade="correct" if (i % 2 == 0) == (arm == "A3") else "wrong",
                                ids=[i, 7]) for i in range(len(self.rows))]
                fake[f"{arm}.{seed}"] = dict.fromkeys(cases.MODES, answers)
        delta = r.contrast(self.rows, fake, "transfer", "A6", "A3", draws=100)
        self.assertEqual(delta["interval"], [0, 0])
        self.assertEqual(delta["repaired"], 320)
        self.assertEqual(delta["lost"], 320)


if __name__ == "__main__":
    unittest.main()
