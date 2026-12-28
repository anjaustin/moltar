"""Checks for the numerical panels, including a second implementation of the vote."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from math import fsum
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grade_memory as g
from grade_memory import d, e
import lookup
import p0


def features(sentence):
    # Set of (region, address) rather than the packed integer used in the runtime.
    coords = set()
    for region, words in enumerate(re.split(r"\d\d:\d\d", sentence.split(" ", 2)[-1])):
        text = b" " + b" ".join(words.strip(".").encode("ascii").split()) + b" "
        for width in (3, 4):
            for i in range(len(text)-width+1):
                address = 197  # low byte of the FNV offset
                for byte in text[i:i+width]:
                    address = ((address ^ byte)*147) % 256
                coords.add(region*256+address)
    return sum(2**i for i in coords)


def vote_inputs(row, signal):
    target = next(s for s in row["evidence"].split(". ") if s.startswith("Bus "+row["route"]+" "))
    a, b = re.findall(r"\d\d:\d\d", target)
    def preference(s):
        delta = fsum(s[b])-fsum(s[a])
        return None if delta == 0 else int(delta > 0)
    return (features(target), int(signal["state"], 16), signal["key"],
            (preference(signal["scores"][0]), preference(signal["scores"][1]), 0, 1, 2), (a, b))


def overlap(x, y):
    differing = bin(x ^ y).count("1")
    total = bin(x).count("1") + bin(y).count("1")
    return (total-differing)/total


def recount(lessons, query):
    # Group on the actual clock strings. The runtime uses digests.
    text, state, _, actions, slots = query
    ranked = []
    for (word, hidden, key, choices, times), gold in lessons:
        score = (overlap(text, word)+overlap(state, hidden))/2
        if score >= .5 and set(times) != set(slots):
            ranked.append((-score, key, times, choices, gold))
    taken, keys, wins = set(), [], [0]*5
    for _, key, times, choices, gold in sorted(ranked):
        group = frozenset(times)
        if group in taken:
            continue
        taken.add(group)
        keys.append(key)
        for i, x in enumerate(choices):
            wins[i] += x == gold
        if len(keys) == 7:
            break
    possible = [(w, x) for w,x in zip(wins, actions) if x is not None and w >= 6]
    if len(keys) == 7 and possible:
        high = max(possible)[0]
        winners = {x for w,x in possible if w == high}
        if len(winners) == 1:
            return keys, wins, (*slots, None)[winners.pop()]
    return keys, wins, None


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.controls, cls.records, cls.audit = g.load()
        cls.memory = g.teach(cls.rows, cls.records)

    def test_manifest(self):
        self.assertEqual(d.locked(), "7f902dfb339924afa0dfeba69d05f7f82f4eaf723cd43aaa80ca2a3c65fe17a9")
        self.assertEqual(d.sha(g.RECORDS/"records.sha256"),
                         "ebb0ddba2e979f2e8c8bcdb33b15c8d2a1ea01609dc0d7ff32e6f28ed77d26d7")
        self.assertEqual(d.sha(d.HERE/"results.jsonl"),
                         "9fee60fabcbcee950353cbd3d5792425c354f6bd1e8580d796d1ff66a53762ec")
        self.assertEqual(len(self.audit), 112)
        self.assertEqual(len(self.records), 1664)
        self.assertEqual(len(self.controls), 448)
        self.assertEqual(len(self.memory.lessons), 128)
        self.assertEqual(len(set(e.structure(d.request(r)) for r in self.rows)), 16)

    def test_split_integrity_and_roles(self):
        prior_ids, prior_times = d.history()
        used_ids, used_times = set(prior_ids), set(prior_times)
        for split in d.SPLITS:
            rows = [r for r in self.rows if r["split"] == split]
            routes = {b for r in rows for b in re.findall(r"\b\d{4}\b", r["evidence"])}
            clocks = {t for r in rows for t in re.findall(r"\d\d:\d\d", r["evidence"])}
            self.assertTrue(used_ids.isdisjoint(routes))
            self.assertTrue(used_times.isdisjoint(clocks))
            used_ids.update(routes)
            used_times.update(clocks)
            self.assertEqual(Counter(r["role"] for r in rows), {0:len(rows)//2, 1:len(rows)//2})
            for row in rows:
                self.assertEqual(g.literal(d.request(row)), row["gold"])
            if split != "lessons":
                for a,b,c in zip(rows[::3], rows[1::3], rows[2::3]):
                    self.assertEqual((a["variant"], b["variant"], c["variant"]), ("base", "swap", "stable"))
                    self.assertEqual(a["gold"], c["gold"])
                    self.assertNotEqual(a["gold"], b["gold"])
                    self.assertEqual(d.request(a).sentence, d.request(c).sentence)
                    self.assertEqual(d.request(a).options(), d.request(b).options())

    def test_every_vote(self):
        feedback = []
        for i,r in enumerate(self.rows):
            parsed = vote_inputs(r, self.records[i])
            case = d.request(r)
            self.assertEqual(parsed[0], e.structure(case))
            if r["split"] == "lessons":
                feedback.append((parsed, parsed[-1].index(r["gold"])))
                continue
            keys, wins, value = recount(feedback, parsed)
            result = self.memory.decide(case.route, case.body, lambda _:self.records[i])
            self.assertEqual((tuple(keys), tuple(wins), value),
                             (result.neighbors, result.votes, result.time), i)

    def test_full_report(self):
        expected = json.loads((d.HERE/"results.jsonl").read_bytes())
        self.assertEqual(g.evaluate(), expected)
        self.assertEqual(expected["snapshot"], e.digest(self.memory.snapshot()))
        self.assertFalse(expected["familiar"]["gate"])
        self.assertFalse(expected["rewrite"]["gate"])

    def test_numerical_discrepancy_retained(self):
        errors = [(i, j, slot) for i, check in self.audit.items()
                  for j, view in enumerate(check["scores"]) for t, scores in view.items()
                  for slot, v in enumerate(scores) if abs(v-self.records[i]["scores"][j][t][slot]) > .0001]
        self.assertEqual(errors, [(939,1,0), (939,1,2)]*2)
        diagnostic = json.loads((d.HERE/"drift.jsonl").read_bytes())
        self.assertEqual(diagnostic["row"], 939)
        self.assertTrue(diagnostic["copies_match_original_states"])
        runs = diagnostic["comparisons"]
        self.assertEqual(runs["two"]["max_difference_from_audit"], 0)
        self.assertEqual(runs["original"]["max_difference_from_primary"], 0)
        self.assertEqual(runs["original"], runs["copies"])
        self.assertGreater(runs["original"]["max_difference_from_audit"], .0001)

    def test_feedback_in_one_direction_does_not_store_a_clock(self):
        # All seven experiences below use different buses and times from the new request.
        case = d.request(self.rows[128])
        memory = e.Memory()
        for j in range(0, 56, 8):
            r = self.rows[j]
            self.assertNotIn(r["gold"], case.clocks)
            before = memory.decide(case.route, case.body, lambda _:self.records[128])
            self.assertEqual(before.status, "ABSTAIN")
            memory = memory.learn(d.request(r), self.records[j], r["gold"])
        after = memory.decide(case.route, case.body, lambda _:self.records[128])
        self.assertEqual(after.time, "18:19")

    def test_previous_comparison(self):
        counts = lookup.replay()
        def total(method):
            return counts["initial"][method] + counts["replication"][method]
        self.assertEqual(total("single"), {"right":1462, "wrong":74})
        self.assertEqual(total("check"), {"right":1530, "wrong":6})
        self.assertEqual(total("checked"), {"right":1456, "withheld":80})
        self.assertEqual(total("multi"), {"right":1385, "wrong":6, "withheld":145})
        self.assertEqual(total("multi_checked"), {"right":1379, "withheld":157})
        self.assertEqual(total("literal"), {"right":1536})

    def test_cli_seed_and_replay(self):
        def invoke(*args):
            buf = StringIO()
            with patch.object(sys, "argv", ["p0.py", *args]), redirect_stdout(buf):
                p0.main()
            return json.loads(buf.getvalue())

        data = (self.rows, self.controls, self.records, self.audit)
        with TemporaryDirectory() as tmp, patch.object(g, "load", return_value=data):
            dest = str(Path(tmp)/"memory.json")
            self.assertEqual(invoke("seed", "--out", dest)["lessons"], 128)
            repaired = invoke("show", "904", "--memory", dest)
            self.assertEqual(repaired["preferences"], {"full":"10:59", "focus":"14:42"})
            self.assertEqual(repaired["decision"]["time"], "14:42")
            self.assertEqual(repaired["decision"]["votes"]["focus"], 7)
            self.assertEqual(len(repaired["decision"]["neighbors"]), 7)
            self.assertEqual(invoke("show", "1406", "--memory", dest)["decision"]["status"], "ABSTAIN")
            self.assertEqual(invoke("ask", "278", "Bus 278 leaves at 16:40.")["time"], "16:40")
            self.assertEqual(invoke("ask", "278", "Bus 278 moved from 12:10 to 13:40.",
                                    "--memory", dest)["reason"], "no model signals")

    def test_published_decision_counts(self):
        text = (d.HERE/"RESULTS.md").read_text()
        tables = [x.splitlines()[2:] for x in text.split("\n\n") if x.startswith("|")]
        summary = json.loads((d.HERE/"results.jsonl").read_bytes())
        methods = ("all-printed", "full", "focus", "agreement", "first", "second", "cold",
                   "text-only", "state-only", "no-state", "shuffled", "learned", "literal")
        for split, table in zip(("familiar", "rewrite"), tables[:2]):
            self.assertEqual(len(table), len(methods))
            for method, line in zip(methods, table):
                measured = summary[split]["totals"][method]
                columns = ("right", "wrong", "withheld", "swap", "stable", "direction")
                self.assertEqual([int(x.strip(" *")) for x in line.split("|")[2:-1]],
                                 [measured.get(k, 0) for k in columns])
