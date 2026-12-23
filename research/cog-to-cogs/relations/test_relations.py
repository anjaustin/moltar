"""No checkpoint, handset, network or native build needed."""
import copy
from itertools import product
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit
import design
import factors
import scores
import splices
import transfer
import turns


def perfect():
    rows = design.plan()
    for i, x in enumerate(rows):
        task, want = x["task"], design.gold(x)
        if x["kind"] != "ordinary":
            answer = "review"
        elif task.startswith("time"):
            answer = f"Bus {task[-1]} leaves at {want}."
        elif task.startswith("route"):
            answer = f"The destination of bus {task[-1]} is {want}."
        elif task.startswith("dest"):
            answer = f"The destination of the bus leaving {task[5:]} is {want}."
        else:
            time = design.solve(x["docs"])[0][want]
            answer = f"{want} leaves {task} at {time}."
        key, _ = turns.binding.sheet_entry(x, answer)
        x.update(i=i, key=key, native_ns=1, answer=answer, grade="S")
    return rows


class TestRelations(unittest.TestCase):
    def test_truth_table(self):
        # All three inputs are essential under the split in PROTOCOL.md.
        table = {}
        for x in design.plan():
            if x["kind"] != "ordinary" or not x["task"].startswith("dest"):
                continue
            routes, times = audit.evidence(x["docs"])
            last = "last" in x["question"]
            bus = sorted(times, key=times.get, reverse=last)[0]
            bits = (times["K"] > times["M"], last, routes["K"] == "Moss")
            self.assertEqual(design.gold(x), routes[bus])
            self.assertEqual(table.setdefault(bits, routes[bus]), routes[bus])
        self.assertEqual(len(table), 8)
        for mask, value in table.items():
            for i in range(3):
                other = list(mask)
                other[i] = not other[i]
                self.assertNotEqual(table[tuple(other)], value)

    def test_reader(self):
        for c in design.cells():
            docs = c["docs"]
            if c["kind"] == "ordinary":
                times, routes = design.solve(docs)
                self.assertEqual((routes, times), audit.evidence(docs))
                self.assertEqual(design.solve(docs[::-1]), (times, routes))
            else:
                self.assertIsNone(design.solve(docs))
        doc = ["Bus K goes to Moss, and bus M goes to Knoll.",
               "On today's schedule K leaves at 09:20 and M at 09:40."]
        for a, b in (("09:20", "09:40"), ("09:40", "09:60"), (" K ", " M "), ("Moss", "Knoll")):
            self.assertIsNone(design.solve([s.replace(a, b) for s in doc]))

    def test_coverage_and_review(self):
        data = perfect()
        for row in data:
            grade = design.literal(row, row["answer"])
            self.assertEqual(grade, "S" if row["kind"] == "ordinary" else None)
            self.assertIsNone(design.literal(row, row["answer"] + " Extra."))
        results = design.summarize(data)
        self.assertEqual(audit.turns(data, None)["09 bus"], [24, 192])
        for k in ("0", "1"):
            self.assertEqual(results[k]["pairs"]["dest_eight"], 24)
            self.assertEqual(results[k]["pairs"]["key_move_M_n"], 32)
            for counts in results[k]["methods"].values():
                self.assertEqual(counts["correct"], 192)

    def test_partial_truth(self):
        x = next(x for x in design.plan() if x["task"] == "first" and x["kind"] == "ordinary")
        t, _ = design.solve(x["docs"])
        b = min(t, key=t.get)
        self.assertEqual(design.literal(x, f"{b} leaves first at {max(t.values())}."), "C")
        self.assertIsNone(design.literal(x, f"{b} leaves first at {t[b]}. That is untrue."))
        self.assertIsNone(design.time_field("Bus M leaves at 11:25.", "K"))
        self.assertIsNone(design.destination_field("The destination of bus K is Knoll.", "M"))

    def test_byte_binding(self):
        data = perfect()
        data[3]["answer"] += " "
        with self.assertRaises(AssertionError):
            audit.turns(data, None)

    def test_constant_choices(self):
        data = perfect()
        for x in data:
            if x["task"].startswith("dest"):
                x["grade"] = "S" if design.gold(x) == "Knoll" else "C"
        for x in list(design.summarize(data).values())[:2]:
            self.assertEqual(x["dest_first"]["S"] + x["dest_last"]["S"], 96)
            self.assertEqual(x["pairs"]["dest_eight"], 0)
            self.assertEqual(x["pairs"]["dest_query_both"], 0)

    def test_missing_fields(self):
        fields = dict(first="K leaves first.", time_K="K leaves at 09:08.", time_M="M leaves at 09:08.",
                      route_K="Knoll", route_M="The route of M is unknown.")
        routes = dict(K="Knoll", M="Moss")
        result = design.compose(fields, routes, "first")
        self.assertIsNone(result["times_literal"])
        self.assertEqual(result["key_lookup"], "Knoll")
        result = design.compose(dict(fields, first="Maybe K.", time_M="M leaves at 09:07."), routes, "first")
        self.assertIsNone(result["key_literal"])
        self.assertIsNone(result["times_lookup"])
        self.assertEqual(result["times_literal"], "Moss")

    def test_comparison_can_come_from_addition(self):
        rows = []
        for x in design.plan():
            if x["kind"] == "ordinary" and x["task"] in ("first", "last"):
                v = (x["bits"][2] - x["bits"][1]) * (1 if x["task"] == "first" else -1)
                rows.append(dict(x, val=v, val_best=552 if v > 0 else 554, hash=str(v)))
        counts = scores.analyze(rows, 0, "val")["counts"]
        self.assertEqual((counts["nonzero_cycle"], counts["all_four"], counts["query_both"]), (0, 16, 48))
        constant = [dict(x, val=0.0, val_best=1) for x in rows]
        c = scores.analyze(constant, 1, "val")["counts"]
        self.assertEqual((c["ties"], c["outside"], c["all_choices"]), (64, 192, 0))

    def test_smallest_subset(self):
        for i in range(5):
            v = splices.measure([(m >> i) & 1 for m in range(32)])
            self.assertEqual(v["controls"], [i])
            self.assertEqual(v["minimum"], [1 << i])
            self.assertEqual(v["changes"][i], 16)
        v = splices.measure([m & 3 for m in range(32)])
        self.assertEqual((v["minimum"], v["controls"], v["other"]), ([3], [], 16))
        self.assertEqual(splices.measure([0]*32)["minimum"], [0])

    def test_factor_accounting(self):
        from fractions import Fraction
        d = {x: Fraction(7 + 2*(-1)**(x[0]+x[1]) + 3*(-1)**x[4]) for x in factors.BITS}
        result = factors.expansion(d)
        self.assertEqual(result["mean"], 7)
        self.assertEqual({k: c for k, c in result["coefficients"].items() if c}, {"tq": 2, "s": 3})
        self.assertEqual(result["aligned_share"], 4/13)
        self.assertIsNone(factors.expansion(dict.fromkeys(d, Fraction()))["aligned_share"])

    def test_replay_detects_corruption(self):
        block = [dict(side=s, mask=m, ids=[552, 7], text="4b", K=1, M=0, ns=1) for s, m in splices.PLAN]
        self.assertEqual(len(splices.checked(block)), 32)
        for i, field in product((0, 1, 35), ("ids", "K", "text")):
            tampered = copy.deepcopy(block)
            tampered[i][field] = dict(ids=[554, 7], K=2, text="4d")[field]
            with self.assertRaises(AssertionError):
                splices.checked(tampered)

    def test_association(self):
        for c in transfer.cases():
            t, a, r, s = c["bits"]
            routes, times = transfer.source(c["docs"])
            self.assertEqual(routes["K"], transfer.TARGET[a])
            expected = [transfer.TARGET[t ^ a], transfer.TARGET[1 ^ t ^ a]]
            if c["form"] == "unknown":
                self.assertIsNone(times)
            else:
                self.assertEqual((times["K"], times["M"]), transfer.TIMES[::1-2*t])
            for reverse in (0, 1):
                fields = {"time_" + k: f"Bus {k} leaves at {transfer.TIMES[i ^ t ^ reverse]}."
                          for i, k in enumerate("KM")}
                results = transfer.procedures(c["docs"], fields)
                self.assertEqual(results["component"], expected[::1-2*reverse])
                self.assertEqual(results["full"], expected if times else [transfer.UNKNOWN]*2)
                self.assertEqual(results["prior"], expected if c["form"] == "original" else [None]*2)
            for m in ("Bus M leaves at 14:06.", "M leaves at 14:57.", "M leaves at 14:42. Yes.", "K leaves at 14:42."):
                fields = dict(time_K="K leaves at 14:06.", time_M=m)
                self.assertEqual(transfer.procedures(c["docs"], fields)["component"], [None]*2)

    def test_reject_invalid_template(self):
        route = "Bus K goes to Knoll, and bus M goes to Moss."
        for text in ("At 14:42 bus K departs. At 14:06 bus K departs.",
                     "At 14:06 bus K departs. At 14:06 bus M departs.",
                     "At 14:62 bus K departs. At 14:06 bus M departs.",
                     "Buses M and K run today. M leaves at 14:42 and K at 14:06.",
                     "On today's schedule M leaves at 14:42 and K at 14:06. Correction: K leaves at 14:43."):
            self.assertIsNone(transfer.source([route, text]))

    def test_information_loss(self):
        same = dict(platform="host", docs=["literal", "02:41 or 02:42"], replies=dict(time_K="K", time_M="M"))
        rows = [dict(same, methods=dict(full=[v])) for v in ("a", "b", "a", "unknown")]
        rows.append(dict(same, docs=["other", "02:42 or 02:41"], methods=dict(full=["b"])))
        self.assertEqual(audit.collisions(rows, "host"), dict(groups=2, mixed=1, max_distinct=3,
                         min_errors_if_complete=2, max_coverage_without_error=1))

    def test_ledger_composition(self):
        rows = audit.ledger(HERE / "transfer.jsonl")
        audit.transfer(rows, None)
        rows[0]["methods"]["component"][0] = "unsupported"
        with self.assertRaises(AssertionError):
            audit.transfer(rows, None)

    def test_departure_clause_order(self):
        # Chronology, first mention, and departure-clause order differ here.
        row = dict(platform="host", form="intro",
                   docs=["", "Buses K and M run today. M leaves at 14:42 and K at 14:06."],
                   replies=dict(time_K="K leaves at 14:06.", time_M="Bus M leaves at 14:06."),
                   grades=dict(time_K="S", time_M="C"))
        result = audit.placement([], [], [row])["by_clause"]["host intro"]
        self.assertEqual(result, dict(setups=1, first=0, second=1, copied_other=1))
        row["grades"]["time_M"] = "S"
        with self.assertRaises(AssertionError):
            audit.placement([], [], [row])


if __name__ == "__main__":
    unittest.main()
