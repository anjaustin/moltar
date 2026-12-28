from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e


def update(i):
    return e.inspect("278", f"Bus 278 moved from 13:{i:02} to 14:46. Bus 917 leaves at 15:10.")


def record(case):
    # Full and focused both prefer the old time. The distractor wins unrestricted.
    return dict(key=e.digest(case.prompts()), state="5", scores=[
        {v:[-float(j+1)]*4 for j, v in enumerate(("15:10", *case.clocks))},
        {v:[-float(j+1)]*4 for j, v in enumerate(case.clocks)}])


def bank(n=7):
    return e.Memory(e.Lesson.verified(update(i), record(update(i)), "14:46") for i in range(n))


class Evidence(unittest.TestCase):
    def test_direct_path_never_scores(self):
        def blocked(case):
            self.fail("unexpected inference")
        memory = bank()
        a = "Bus 278 leaves at 13:46."
        b = "Bus 278 leaves at 13:00."
        for route, body, status, value in (
                ("278", a, "TIME", "13:46"), ("278", a+"\n"+a, "TIME", "13:46"),
                ("278", a+" "+b, "CONFLICT", None), ("1278", a, "UNKNOWN", None),
                ("278", a+" Bus 278 moved from 13:00 to 13:05.", "ABSTAIN", None),
                ("278", "Bus 278 moved from 13:46 to 13:46.", "ABSTAIN", None)):
            reply = memory.decide(route, body, blocked)
            self.assertEqual((reply.status, reply.time), (status, value))

    def test_invalid_document_never_implies_absence(self):
        for s in ("", "Bus 278 leaves at 24:00.", "Bus 278 leaves at 10:60.",
                  "Bus 278 leaves at 10:26", "Bus 278 might leave at 10:26.",
                  "Bus 278 leaves at 10:26. Cancelled.", "Bus 278 leaves at #.",
                  "Bus 278 leaves at 10:26 or 11:00.", "Bus 278 leaves at １０:２６.",
                  "Bus 278 leaves at 10:26. "*6, "x"*1025):
            for route in ("278", "300"):
                self.assertEqual(e.inspect(route, s).status, "ABSTAIN")

    def test_locality(self):
        a = update(1)
        b = e.inspect("100", "Bus 100 moved from 12:01 to 14:41.")
        c = e.inspect("100", "Bus 100 moved to 12:01 from 14:41.")
        self.assertEqual(e.structure(a), e.structure(b))
        self.assertNotEqual(e.structure(b), e.structure(c))
        self.assertEqual(e.presence("Bus 278."), e.presence(" BUS    278"))
        self.assertEqual(e.similarity(e.structure(a), e.structure(b)), 1.)

    def test_signed_planes(self):
        delta = [1., -1., .001] + [0.]*1021
        self.assertEqual(e.ternary(delta), (1 << 1025) | 1)
        self.assertEqual(e.similarity(e.ternary(delta), e.ternary([-x for x in delta])), 0.)
        for vector in ([], [0.]*1024, [float("nan")]*1024):
            with self.assertRaises(ValueError):
                e.ternary(vector)


class Feedback(unittest.TestCase):
    def test_learning_and_restart(self):
        query = e.inspect("321", "Bus 321 moved from 07:02 to 09:35. Bus 917 leaves at 15:10.")
        mem = bank(6)
        cold = mem.decide(query.route, query.body, record)
        self.assertEqual(cold.status, "ABSTAIN")
        trained = mem.learn(update(6), record(update(6)), "14:46")
        self.assertEqual(len(mem.lessons), 6)
        answer = trained.decide(query.route, query.body, record)
        self.assertEqual((answer.time, answer.reason, answer.votes),
                         ("09:35", "second", (0, 0, 0, 7, 0)))
        self.assertEqual(len(answer.neighbors), 7)
        self.assertEqual(trained.decide(query.route, query.body).status, "ABSTAIN")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"feedback"
            trained.save(path)
            self.assertNotIn("14:46", path.read_text())
            self.assertNotIn("Bus 278", path.read_text())
            self.assertEqual(e.Memory.load(path).decide(query.route, query.body, record), answer)
            with self.assertRaises(FileExistsError):
                mem.save(path)
            path.write_text(path.read_text().replace('"slot":1', '"slot":0', 1))
            with self.assertRaises(ValueError):
                e.Memory.load(path)

    def test_same_pair_cannot_vote(self):
        query = update(6)
        result = bank().decide(query.route, query.body, record)
        self.assertEqual((result.status, len(result.neighbors)), ("ABSTAIN", 6))
        inverted = e.inspect("321", "Bus 321 moved from 14:46 to 13:06. Bus 917 leaves at 15:10.")
        self.assertEqual(bank().decide("321", inverted.body, record).status, "ABSTAIN")

    def test_no_duplicate_votes(self):
        mem = bank()
        with self.assertRaises(ValueError):
            mem.learn(update(0), record(update(0)), "13:00")
        changed = e.inspect("321", "Bus 321 moved from 13:00 to 14:46. Bus 917 leaves at 15:10.")
        mem = bank(6).learn(changed, record(changed), "14:46")
        self.assertEqual(mem.decide("278", update(55).body, record).status, "ABSTAIN")

    def test_weak_support_and_verified_deferrals(self):
        examples = bank().lessons
        query = update(55)
        for n, result in ((1, "TIME"), (2, "ABSTAIN")):
            m = e.Memory([replace(x, slot=0) if i < n else x for i,x in enumerate(examples)])
            self.assertEqual(m.decide("278", query.body, record).status, result)
        deny = e.Memory(replace(x, slot=2) for x in examples)
        self.assertEqual(deny.decide("278", query.body, record).reason, "verified deferrals")

    def test_equal_votes_over_opposite_actions(self):
        mem = e.Memory(replace(x, slot=0) for x in bank().lessons)
        query = update(55)
        trace = e.observe(query, record(query))
        result = e.route(query, replace(trace, full=1), mem.lessons)
        self.assertEqual((result.status, result.reason), ("ABSTAIN", "actions disagree"))
        self.assertEqual(e.route(query, trace, mem.lessons).time, "13:55")

    def test_rank_ties(self):
        query = update(55)
        r = record(query)
        r["scores"][0]["13:55"] = r["scores"][0]["14:46"]
        self.assertIsNone(e.observe(query, r).full)
        self.assertEqual(e.observe(query, r).focus, 0)

    def test_reject_unbound_feedback(self):
        q = update(5)
        for value in ("15:10", "12:00", "UNKNOWN", "CONFLICT"):
            with self.assertRaises(ValueError):
                e.Memory().learn(q, record(q), value)
        with self.assertRaises(ValueError):
            e.Memory().learn(q, record(update(7)), "14:46")
        with self.assertRaises(ValueError):
            e.Memory().learn(e.inspect("278", "Bus 278 leaves at 11:00."), {}, "11:00")

    def test_bad_measurements(self):
        q = update(5)
        for state in ("0", hex((1 << 1024)+1), hex(1 << 2048)):
            with self.assertRaises(ValueError):
                e.observe(q, dict(record(q), state=state))
        for seq in ([], [-1.]*3, [float("nan")]*4, [0., 0., 1., 0.]):
            r = record(q)
            r["scores"][1]["14:46"] = seq
            with self.assertRaises(ValueError):
                e.observe(q, r)
        r = record(q)
        del r["scores"][0]["15:10"]
        with self.assertRaises(ValueError):
            e.observe(q, r)

    def test_bounded_bank(self):
        lesson = bank(1).lessons[0]
        with self.assertRaisesRegex(ValueError, "limit"):
            e.Memory([lesson]*(e.CAPACITY+1))
