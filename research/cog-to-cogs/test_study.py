"""Model-free checks: python3 -B -m unittest discover -s research/cog-to-cogs."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest

import completion
from replay import distance
from report import blank_reviews, flag, grade, neighbor_pairs, summarize
from study import HERE, fixtures, validate
from verb import cases


def example():
    case = fixtures()[0]
    q = case["question"].encode()
    answer = b"12 lamps."
    header = struct.pack("<III", 0x4D4F4C54, 3, 1).ljust(160, b"\0")
    snapshot = (header + struct.pack("<III", len(q), len(answer), 1) + q + answer).hex()
    record = dict(stock=snapshot, stdout=answer.decode()+"\n", rows=[], reverse=0)
    for i in range(4):
        note = i < 2
        prompt = ("\nContext:\n" + "\n".join(case["docs"]) + "\n" +
                  (case["note"] if note else "") + "\nQuestion: " + q.decode() + "\n")
        top = [[[t+j, 5-j, piece.hex()] for j in range(5)]
               for t, piece in [(1, answer), (2, b"end")]]
        record["rows"].append(dict(order=i, note=int(note), observe=i % 2, first_ns=1,
                                   complete_ns=2, save_ns=3, rss_bytes=4, passages=[0, 1],
                                   prompt=list(prompt.encode()), prompt_hex=prompt.encode().hex(),
                                   snapshot=snapshot, stop=1, ids=[1, 2], top=top if i % 2 else []))
    return case, record


class TestStudy(unittest.TestCase):
    def test_arm_integrity(self):
        case, record = example()
        validate(case, record)
        for key, replacement in (("ids", [1, 3]), ("passages", [1, 0]), ("stop", 0),
                                 ("prompt", [1]), ("snapshot", record["stock"][:-2])):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                bad = copy.deepcopy(record)
                bad["rows"][0][key] = replacement
                validate(case, bad)
        for field, value in enumerate([7, float("nan"), "00"]):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                bad = copy.deepcopy(record)
                bad["rows"][1]["top"][0][0][field] = value
                validate(case, bad)

    def test_shadow_flags(self):
        case, record = example()
        arm = validate(case, record)[1]
        for answer in ("12 lamps.", "2 violet lamps.", "32 doors.", "20 lampshades."):
            self.assertIsNone(flag(dict(answer=answer, observed=arm)))
        for answer in ("20 lamps", "12 lamps. Then 20 lamps.", "20 lamps. Actually 12 lamps."):
            self.assertEqual(flag(dict(answer=answer, observed=arm))["quantity"], "20")

    def test_review_bytes(self):
        item = dict(case=fixtures()[0], key="0:hash", answer="12 lamps.")
        runs = {"host": {(0, 1): item}}
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "review.json"
            reviews = blank_reviews(runs)
            reviews[item["key"]]["grade"] = "pass"
            file.write_text(json.dumps(reviews))
            grade(runs, file)
            item["answer"] += " Actually 22."
            with self.assertRaises(AssertionError):
                grade(runs, file)

    def test_exactly_one_intervention(self):
        case, record = example()
        case.update(task="total")
        # Hold all prompt tokens fixed, with the raw greedy score for " has"
        # still on top when the intervention replaces it.
        for i, row in enumerate(record["rows"]):
            changed = i >= 2
            row.update(note=0, intervene=int(changed), changed_at=1 if changed else -1,
                       prompt=record["rows"][3]["prompt"], prompt_hex=record["rows"][3]["prompt_hex"],
                       ids=[1, 6034 if changed else 1178, 3, 4])
            parts = [b"The Arch", b" has", b" 12 lamps.", b"stop"]
            if row["observe"]:
                row["top"] = [[[token+j, 5-j, piece.hex()] for j in range(5)]
                              for token, piece in zip([1, 1178, 3, 4], parts)]
            if changed:
                parts[1] = b" contains"
            answer = b"".join(parts[:-1])
            data = bytearray.fromhex(record["stock"])[:-len(b"12 lamps.")]
            struct.pack_into("<I", data, 164, len(answer))
            row["snapshot"] = (data + answer).hex()
        validate(case, record)
        for index in (0, 1):
            with self.subTest(index=index), self.assertRaises(AssertionError):
                bad = copy.deepcopy(record)
                bad["rows"][3]["top"][index][0][1] += 1
                validate(case, bad)

    def test_neighbors(self):
        inputs = fixtures(True)
        self.assertEqual(len(inputs), 24)
        trials = {(i, 1): dict(case=c, answer=str(c["total"]), grade="pass",
                               observed=dict(prompt=[c["total"], c["other"]], passages=[0, 1]))
                  for i, c in enumerate(inputs)}
        trials[1, 1].update(grade="wrong", answer="17 bulbs.")
        trials[2, 1].update(grade="wrong")
        result = neighbor_pairs(trials, 1)
        self.assertEqual(result["pairs"], {"both_pass": 10, "lost": 1, "gained": 1})
        self.assertEqual(result["copies"], {"below": [], "above": [1]})
        trials[0, 1]["observed"]["prompt"][0] += 1
        with self.assertRaises(AssertionError):
            neighbor_pairs(trials, 1)

    def test_scope(self):
        prompts = cases()
        self.assertEqual(len({(c["question"], *c["docs"]) for c in prompts}), 36)
        for offset in range(0, 36, 12):
            total, left, right, missing, conflict = (prompts[offset+i] for i in (0, 8, 9, 10, 11))
            self.assertEqual(total["docs"], left["docs"])
            self.assertEqual(total["docs"], right["docs"])
            self.assertEqual(total["total"], left["total"] + right["total"])
            self.assertIsNone(missing["total"])
            self.assertIsNone(conflict["total"])

    def test_completion_scope(self):
        rows = completion.cases()
        self.assertEqual(len({(c["question"], *c["docs"]) for c in rows}), 39)
        for c in rows:
            name = c["family"]["subject"]
            unit = c["question"].split()[2]
            # The rule checks the requested scope. It has no arithmetic oracle.
            prefix = f"The {name} has 999 {unit}."
            for docs in (c["docs"], c["docs"][::-1]):
                self.assertEqual(completion.scope(c["question"], docs, prefix), c["task"] == "direct")
                self.assertFalse(completion.scope(c["question"], docs, f"The {name} has 3 plain {unit}."))
                self.assertFalse(completion.scope(c["question"], docs, f"The Shelf has 12 {unit}."))

    def test_passive_endings(self):
        case = completion.cases()[0]
        parts = [b"The Rack has 3 striped shirts.", b" It has 18 shirts.", b" It has 50 shirts."]
        trial = dict(answer=b"".join(parts).decode(),
                     observed=dict(changed_at=-1, ids=[12, 13, 14, 7], stop=1,
                                   top=[[[12+i, 5, part.hex()]] for i, part in enumerate(parts)]
                                       + [[[7, 5, ""]]]))
        trial["observed"]["top"][1].append([7, 4, ""])
        seq = completion.endings(case, trial)
        self.assertEqual([completion.chosen(seq, p)["tokens"] for p in completion.POLICIES],
                         [3, 1, 1, 2])
        trial["observed"]["top"][1].pop()
        trial["observed"]["top"][2][0][2] = b" Other.".hex()
        trial["answer"] = (parts[0] + parts[1] + b" Other.").decode()
        changed = completion.endings(case, trial)
        self.assertEqual(completion.chosen(changed, "scope"), seq[1])
        self.assertEqual(completion.chosen(changed, "stop_in_five"), changed[-1])

    def test_published_pairs(self):
        """Recount the primary results without models or the large trace archive."""
        data = [json.loads(line) for line in (HERE / "replies.jsonl").read_text().splitlines()]
        self.assertEqual(len(data), 96)
        for name, inputs, expected in (("initial", fixtures(), (16, 27, 11, 0)),
                                      ("neighbors", fixtures(True), (11, 23, 13, 1)),
                                      ("verb", cases(), (6, 2, 2, 6))):
            rows = [r for r in data if r["study"] == name]
            self.assertEqual(len(rows), len(inputs))
            control, treatment = ("control", "intervention") if name == "verb" else ("no_note", "note")
            totals = []
            for i, (r, c) in enumerate(zip(rows, inputs)):
                self.assertEqual((r["i"], r["question"], r["docs"], r["target"]),
                                 (i, c["question"], c["docs"], c["total"]))
                self.assertEqual(sorted(r["passages"]), [0, 1])
                self.assertEqual(r["task"], c.get("task", "total"))
                if name != "verb":
                    prompt = ("\n" + c["note"]).encode().hex()
                    item = dict(answer=r["note"]["answer"], observed={"prompt_hex": prompt})
                    self.assertEqual(bool(flag(item)), r["note"]["flag"])
                if r["task"] == "total":
                    totals.append((r[control]["grade"] == "pass", r[treatment]["grade"] == "pass"))
            self.assertEqual((sum(a for a, b in totals), sum(b for a, b in totals),
                              totals.count((False, True)), totals.count((True, False))), expected)

    def test_published_endings(self):
        data = [json.loads(line) for line in (HERE / "endings.jsonl").read_text().splitlines()]
        self.assertEqual(len(data), 39)
        for label, expected in (("control", [(5, 1, 5), (5, 7, 4), (5, 3, 5), (5, 1, 5)]),
                                ("intervention", [(7, 1, 4), (11, 7, 3), (8, 3, 4), (11, 1, 4)])):
            counts = {p: [0, 0, 0] for p in completion.POLICIES}
            for i, (row, case) in enumerate(zip(data, completion.cases())):
                self.assertEqual(row["i"], i)
                for field in ("task", "question", "docs"):
                    self.assertEqual(row[field], case[field])
                reply = row[label]
                seq = reply["endings"]
                self.assertEqual(seq[-1]["end"], len(reply["answer"].encode()))
                for candidate in seq:
                    prefix = reply["answer"].encode()[:candidate["end"]].decode()
                    self.assertEqual(candidate["scope"],
                                     completion.scope(row["question"], row["docs"], prefix))
                category = min(2, completion.TASKS.index(row["task"]))
                for policy, hits in counts.items():
                    selected = completion.chosen(seq, policy)
                    self.assertEqual(seq.index(selected), reply["selected"][policy])
                    hits[category] += int(selected["grade"] == "pass")
            self.assertEqual([tuple(v) for v in counts.values()], expected)

    def test_pair_counts(self):
        cases = fixtures()
        self.assertEqual(len({(c["question"], *c["docs"]) for c in cases}), 36)
        trials = {}
        for i, case in enumerate(cases):
            self.assertNotEqual(case["total"], case["other"])
            for note in (0, 1):
                trials[i, note] = dict(case=case, grade="pass", answer=str(case["total"]),
                                       observed=dict(passages=[0, 1], prompt=[case["total"], case["other"]],
                                                     prompt_hex=("\n"+case["note"]).encode().hex()))
        table = summarize(trials)
        self.assertEqual(table["note"]["total_held"]["exact_same_reply"], 36)
        self.assertEqual(table["note"]["other_held"]["exact_same_reply"], 0)
        self.assertEqual(table["no_note"]["other_held"]["all_correct"], 12)

    def test_distance(self):
        self.assertAlmostEqual(distance([1, 2], [2, 4]), 0)
        self.assertAlmostEqual(distance([1, 2], [-1, -2]), 2)
        self.assertAlmostEqual(distance([1, 2], [2, -1]), 1)
