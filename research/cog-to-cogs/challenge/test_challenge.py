"""Model-free adversarial controls for studies 24–26."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys
import unittest
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import challenge as c
import labels
import options
import recount_challenge as audit
import rows


def answers(case, swap=0):
    x, y = case["clocks"][::1-2*(case["bits"][0] ^ swap)]
    return dict(time_K=f"Bus K leaves at {x}.", time_M=f"Bus M leaves at {y}.")


class Challenge(unittest.TestCase):
    def test_previous_denominators(self):
        self.assertEqual(audit.historical(), dict(sentences=36, assignments=14, pairs=7,
                         supported=[139, 240], last_clock=[99, 240]))

    def test_balance(self):
        for form in c.FORMS:
            cases = [x for x in c.cases() if x["form"] == form]
            self.assertEqual({tuple(x["bits"]) for x in cases}, set(product(range(2), repeat=4)))
            subset = [x for x in cases if x["phone"]]
            if form in c.PHONE:
                self.assertEqual(len(subset), 8)
                for indices in combinations(range(4), 3):
                    self.assertEqual({tuple(x["bits"][i] for i in indices) for x in subset},
                                     set(product(range(2), repeat=3)))
            else:
                self.assertFalse(subset)

    def test_actual_text(self):
        for x in c.cases():
            form, routes, printed, times = audit.parse(x["docs"])
            self.assertEqual(form, x["form"])
            if form == "unknown":
                self.assertFalse(times)
                self.assertFalse(any(c.gold(x).values()))
                continue
            self.assertEqual(times, {k: c.gold(x)["time_" + k] for k in "KM"})
            self.assertEqual(times != printed, form == "reversed")
            for key, func in (("dest_first", min), ("dest_last", max)):
                self.assertEqual(c.gold(x)[key], routes[func(times, key=times.get)])

    def test_reversal_and_uncertainty(self):
        group = {r["form"]: r for r in c.cases() if not any(r["bits"])}
        same = answers(group["base"])
        inputs = []
        for form in ("correct", "reversed", "unknown"):
            x = group[form]
            self.assertEqual(c.methods(x, same)["component"], ["Knoll", "Moss"])
            self.assertEqual(c.methods(x, same)["old"], [None]*2)
            inputs.append(dict(x, replies=same))
        self.assertEqual(audit.reduced(inputs), dict(setups=3, groups=1, mixed=1, most_distinct=3,
                                                     min_failures=2, safe_max=0))
        self.assertEqual(c.methods(group["reversed"], answers(group["reversed"], 1))["component"], ["Moss", "Knoll"])

    def test_perfect_reports_still_defer(self):
        for x in c.cases():
            if x["form"] == "unknown":
                continue
            perfect = answers(x, int(x["form"] == "reversed"))
            pair = c.methods(x, perfect)["component"]
            if x["form"] in ("before", "after"):
                self.assertEqual(pair, [None, None])
            else:
                self.assertEqual(pair, [c.gold(x)[k] for k in ("dest_first", "dest_last")])

    def test_malformed_fields(self):
        x = next(x for x in c.cases() if x["form"] == "base")
        y = answers(x)
        for text in ("Bus M leaves at 99:03.", y["time_K"], y["time_K"].replace("K", "M"),
                     y["time_M"] + " Or later.", "M leaves at 15:22."):
            self.assertEqual(c.methods(x, dict(y, time_M=text))["component"], [None]*2)

    def test_grade_only_complete_matches(self):
        self.assertEqual(c.literal("time_M", "M leaves at 17:03.", "17:03"), "S")
        self.assertEqual(c.literal("time_M", "M leaves at 17:03.", None), "C")
        self.assertIsNone(c.literal("time_M", "M leaves at 17:03. No.", "17:03"))
        self.assertIsNone(c.literal("dest_first", "The destination of bus K is Moss.", "Moss"))

    def test_option_grade(self):
        items = options.plan()
        self.assertEqual(Counter(x["order"] for x in items), {"KM": 128, "MK": 128, "free": 128})
        for item in items:
            key, times = options.target(item)
            other = "M" if key == "K" else "K"
            phrase = key + " leaves " + item["task"]
            self.assertEqual(options.literal(item, phrase + " at " + times[key] + "."), "S")
            self.assertEqual(options.literal(item, phrase + " at " + times[other] + "."), "C")
            self.assertIsNone(options.literal(item, phrase + ", so " + other + "."))

    def test_fixed_first_option(self):
        data = [dict(x, token=552, grade="C", runtime=int(x["task"] == "last") * (1 if x["order"] == "KM" else -1),
                     dense=0) for x in options.plan()]
        times = {j: dict(x, grades={"time_K": "S", "time_M": "S"}) for j, x in enumerate(c.cases())}
        summary = options.summarize(data, times)
        self.assertEqual(summary["exchange"]["runtime+-"], 64)
        self.assertEqual(summary["exchange"]["dense00"], 64)
        self.assertEqual(summary["KM"]["runtime_right"], 32)
        self.assertEqual(summary["MK"]["both_ids"], 0)

    def test_controls_are_stronger_than_endpoint_exchange(self):
        seq = [i % 2 for i in range(32)]
        seq[7] = 2
        m = rows.splices.measure(seq)
        self.assertTrue(m["transfers"])
        self.assertEqual(m["controls"], [])
        self.assertEqual(m["other"], 1)
        self.assertIsNone(rows.clock("16:03 and 17:03."))
        self.assertEqual(rows.clock("16:03, so 16:03."), "16:03")

    def test_detect_invalid_native_selection(self):
        control = dict(first=0, last=1, swapped=0, ns=1)
        with self.assertRaises(AssertionError):
            c.validate_decision(control, ["Knoll", "Moss"])
        c.validate_decision(dict(control, swapped=1), ["Knoll", "Moss"])

    def test_label_balance_and_scoring(self):
        data = labels.plan()
        for i, x in enumerate(data):
            reply = f"Bus {x['bus']} leaves at {x['times'][x['pos']]}."
            x.update(i=i, answer=reply, grade="S", key=c.binding.sheet_entry(x, reply)[0])
        self.assertEqual(audit.labels(data), labels.summarize(data))
        self.assertEqual(sum(x["joint"] for x in labels.summarize(data).values()), 176)
        data[0]["grade"] = "C"
        with self.assertRaises(AssertionError):
            audit.labels(data)

    def test_clock_vs_grade(self):
        x = dict(times=["08:14", "08:36", "08:52"])
        for text, field in (("08:14, so 08:14.", "1"), ("First", "missing"), ("08:51", "absent"),
                            ("08:14 or 08:52", "ambiguous"), ("Bus T leaves at 08:52.", "3")):
            self.assertEqual(labels.position(dict(x, answer=text)), field)

    def test_scope_of_assignment_reader(self):
        prefix = "On today's schedule M leaves at 20:57 and K at 10:03."
        status = " The times are confirmed. The bus labels in this timetable are "
        self.assertEqual(audit.source_orders(prefix), {"K"})
        self.assertEqual(audit.source_orders(prefix + status + "reversed."), {"M"})
        self.assertEqual(audit.source_orders(prefix + status +
                         "guesses. It is unknown which bus leaves at which time."), {"K", "M"})
        for bad in (prefix + status + "not reversed.", prefix + " Actually, no.", prefix.replace("20:", "24:"),
                    prefix.replace("20:57", "10:03"), prefix.replace("K", "M"),
                    "Yesterday. " + prefix, prefix + " The ticket office opens at 15:23."):
            self.assertIsNone(audit.source_orders(bad))


class Recorded(unittest.TestCase):
    def test_compact_records(self):
        digests = {
            "cases": "a0d41a420cf02621d080cb4605986b4a1957f994d4ef0e49667e44d6e977d84d",
            "options": "bd37277f8da5c99f0be6166e3c1699bc810b9ee257b2e1447ca39c2aff854d7b",
            "rows": "ac6085387b9c1dc4a88f07eff4ecfa500f218dd4ef10883619a752de5d8bdf61",
            "labels": "01341704e1cd7475ac7ba745e0c258c721fe4724dd3411e3628801f80068d155",
        }
        for name, h in digests.items():
            self.assertEqual(sha256((HERE / (name + ".jsonl")).read_bytes()).hexdigest(), h)
        counts = audit.check()
        self.assertEqual(counts["schedules"]["phone"]["edits"]["same_four"], 2)
        self.assertEqual(counts["schedules"]["host"]["edits"]["same_three_way"], 1)
        self.assertEqual(counts["options"]["+-"], 64)
        self.assertEqual(counts["options"]["MK_joint_given_times"], 8)
        self.assertEqual(counts["interventions"]["minute_changed"]["tracking"], 6)

    def test_one_token_witness(self):
        data = audit.ledger(HERE / "cases.jsonl")
        a, b = data[130], data[153]
        self.assertTrue(a["platform"] == b["platform"] == "phone")
        self.assertEqual(a["replies"], b["replies"])
        self.assertEqual(a["methods"]["component"], b["methods"]["component"])
        self.assertEqual(a["docs"][1].replace("correct.", "reversed."), b["docs"][1])
        self.assertEqual(audit.source_orders(a["docs"][1]), {"K"})
        self.assertEqual(audit.source_orders(b["docs"][1]), {"M"})
        self.assertEqual(audit.reduced([a, b], extra=True)["min_failures"], 1)
        b["methods"]["component"].reverse()
        with self.assertRaises(AssertionError):
            audit.schedules(data)

    def test_three_way_witness(self):
        data = audit.ledger(HERE / "cases.jsonl")
        group = [data[i-1] for i in (9, 104, 150)]
        self.assertEqual(audit.reduced(group, True), dict(setups=3, groups=1, mixed=1, most_distinct=3,
                                                          min_failures=2, safe_max=0))

    def test_different_effect_of_same_vectors(self):
        a, b = audit.ledger(HERE / "rows.jsonl")[0:9:8]
        self.assertEqual(a["span"], b["span"])
        self.assertEqual(a["sequence"], [i & 1 for i in range(32)])
        self.assertEqual(b["sequence"], [int(bool(i & 5)) for i in range(32)])
        self.assertEqual(b["minimum"], [5])
        self.assertEqual(b["grades"], ["S", "C"])

    def test_corrupt_mask_and_answer(self):
        cases = audit.ledger(HERE / "cases.jsonl")
        cubes = audit.ledger(HERE / "rows.jsonl")
        cubes[8]["sequence"][4] = 0
        with self.assertRaises(AssertionError):
            audit.interventions(cubes, cases)
        items = audit.ledger(HERE / "options.jsonl")
        items[0]["answer"] += " "
        with self.assertRaises(AssertionError):
            audit.options(items, cases)

    def test_middle_and_last(self):
        data = audit.ledger(HERE / "labels.jsonl")
        patterns = {}
        for x in data:
            if x["form"] == "three":
                patterns.setdefault(tuple(x["docs"]), [""]*3)[x["pos"]] = labels.position(x)
        self.assertEqual(Counter("".join(v) for v in patterns.values()), {"123": 66, "133": 6, "323": 72})
        self.assertEqual(sum(x["grade"] == "C" for x in data), 91)
        self.assertTrue(all(labels.position(x) == str(len(x["times"])) for x in data if x["grade"] == "C"))


if __name__ == "__main__":
    unittest.main()
