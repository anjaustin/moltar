"""Safety boundaries and exchange algebra without a checkpoint or labels."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recover as r
from recover import e
import withdrawal
import verified


def example():
    return r.inspect("278", "Bus 199 leaves at 02:15. Bus 278 moved from 13:03 to 13:46.")


def reading(case, left=-5., right=-2.):
    return r.local(case, {t:[v, 0., 0., 0.] for t,v in zip(case.clocks, (left, right))})


def raw(case):
    local = reading(case)["scores"]
    full = {t:local.get(t, [-1.]*4) for t in case.options()[0]}
    return dict(key=e.digest(case.prompts()), state="10", scores=[full, local])


def lessons(case, match=False, slot=1):
    items = []
    for i in range(7):
        t = e.Trace(e.digest(["example", i]), e.digest(["pair", i]),
                    e.structure(case) if match else 1 << 767, 16 if match else 64, 1, 1)
        items.append(e.Lesson(t, slot))
    return e.Memory(items)


def forbidden(*args):
    raise AssertionError("unnecessary model call")


class Exchange(unittest.TestCase):
    def test_only_local_values_move(self):
        base = example()
        shadow = r.exchanged(base)
        self.assertEqual(shadow.sentence, "Bus 278 moved from 13:46 to 13:03.")
        self.assertEqual(shadow.body, shadow.sentence)
        self.assertNotIn("02:15", shadow.prompts()[1])
        self.assertEqual(r.exchanged(shadow).prompts()[1], base.prompts()[1])
        self.assertEqual(r.form(base), r.form(shadow))
        self.assertEqual(shadow.clocks, base.clocks[::-1])

    def test_clock_bias_cancels(self):
        base = example()
        other = r.exchanged(base)
        # Both prefer 13:03. Its advantage *increases* in the second position.
        self.assertEqual(r.paired(base, reading(base,-2,-4), reading(other,-7,-1)), -2.)
        for bias in (0, 3, 1e4):
            score = r.paired(base, reading(base,-2-bias,-4), reading(other,-7,-1-bias))
            self.assertEqual(score, -2.)
        self.assertEqual(r.paired(base, reading(base,-1,-8), reading(other,-8,-1)), 0.)
        self.assertIsNone(r.position(0.4999))
        self.assertEqual((r.position(-0.5), r.position(0.5)), (1,0))

    def test_reject_reusing_the_original(self):
        case = example()
        with self.assertRaises(ValueError):
            r.paired(case, reading(case), reading(case))
        for v in (float("inf"), float("nan"), 1.):
            with self.assertRaises(ValueError):
                r.margin(case, reading(case, v))
        for wrong in ([], [-2]*3, [-1]*5):
            x = reading(case)
            x["scores"][case.clocks[0]] = wrong
            with self.assertRaises(ValueError):
                r.margin(case, x)

    def test_probe_identity(self):
        pattern = r.form(example())
        cases = [r.synthetic(pattern, *spec) for spec in r.PROBES]
        vals = [[reading(c), reading(r.exchanged(c))] for c in cases]
        self.assertEqual(r.check_probes(pattern, vals), (1,)*7)
        self.assertEqual(r.support(cases[0], (1,)*7), (0,6))
        with self.assertRaises(ValueError):
            r.check_probes(pattern, vals[1:])
        with self.assertRaises(ValueError):
            r.check_probes(pattern, vals[::-1])
        with self.assertRaises(ValueError):
            r.check_probes("moved to # from #", vals)

    def test_only_allowed_forms_have_unique_addresses(self):
        masks = set()
        for pattern in r.FORMS:
            case = r.synthetic(pattern, "278", "09:31", "17:50")
            self.assertEqual(r.inspect(case.route, case.body), case)
            masks.add(e.structure(case))
        self.assertEqual(len(masks), 24)
        with self.assertRaises(ValueError):
            r.synthetic("leaves at # or #", "278", "12:00", "13:00")


class Policy(unittest.TestCase):
    def run_case(self, memory=None, votes=(1,)*7, measure=raw, score=reading):
        c = example()
        bank = lessons(c) if memory is None else memory
        return r.decide(bank, c.route, c.body, measure, score, {r.form(c):votes})

    def test_recover_from_current_input_only(self):
        result = self.run_case()
        self.assertEqual(result.previous.reason, "insufficient experience")
        self.assertEqual(result.support, (0,7))
        self.assertEqual((result.decision.sources, result.decision.time), ((2,), "13:46"))
        self.assertEqual(self.run_case(votes=(1,)*6+(None,)).decision.time, "13:46")

    def test_weak_or_opposed_evidence(self):
        for votes in ((1,)*5+(0,)*2, (None,)*7):
            self.assertEqual(self.run_case(votes=votes, score=forbidden).decision.status, "ABSTAIN")
        for give in ((-1.,-4.),(-1.,-7.)):
            result = self.run_case(score=lambda case:reading(case, *give))
            self.assertEqual(result.decision.status, "ABSTAIN")
            self.assertEqual(result.decision.reason, "weak or opposing comparison")

    def test_no_recovery_needed(self):
        result = self.run_case(lessons(example(), True), score=forbidden)
        self.assertEqual(result.previous, result.decision)
        self.assertEqual(result.decision.time, "13:46")
        for result in (self.run_case(e.Memory(), measure=forbidden, score=forbidden),
                       self.run_case(measure=None, score=forbidden)):
            self.assertEqual(result.decision.status, "ABSTAIN")

    def test_verified_feedback_has_priority(self):
        for slot in (0,2):
            m = lessons(example(), True)
            memory = e.Memory([replace(m.lessons[0], slot=slot), *m.lessons[1:]])
            self.assertEqual(self.run_case(memory, score=forbidden).decision.reason, "verified veto")
        memory = lessons(example()).learn(example(), raw(example()), "ABSTAIN")
        self.assertEqual(self.run_case(memory, score=forbidden).decision.reason, "verified veto")

    def test_boundary_is_document_wide(self):
        memory = lessons(example())
        for body, expected in (
                ("Bus 278 leaves at 11:15.", "TIME"),
                ("Bus 211 leaves at 12:30.", "UNKNOWN"),
                ("Bus 278 leaves at 11:15. Bus 278 leaves at 12:30.", "CONFLICT"),
                ("Bus 278 may depart at 11:15 instead of 12:30.", "ABSTAIN"),
                ("Bus 278 has shifted to 12:30 from 10:00. Bus 278 leaves at 10:00.", "ABSTAIN"),
                ("Bus 278 has shifted to 12:30 from 10:00. Cancelled.", "ABSTAIN"),
                ("Bus 278 has shifted to 11:15 from 25:41.", "ABSTAIN"),
                ("Bus 278 has shifted to 11:15 from 11:15.", "ABSTAIN"),
                ("Bus 278 leaves at 12:30. "*6, "ABSTAIN")):
            result = r.decide(memory, "278", body, forbidden, forbidden, {})
            self.assertEqual(result.decision.status, expected)


class Withdrawals(unittest.TestCase):
    def test_active_predicate_in_both_orders(self):
        bank = lessons(example())
        for live, old in (("00:00", "23:59"), ("23:59", "00:00"), ("06:31", "06:30")):
            for clause in (f"departs at {live} and no longer leaves at {old}",
                           f"no longer leaves at {old} and departs at {live}",
                           f"is no longer due at {old} but at {live}",
                           f"is due at {live} and no longer at {old}"):
                body = f"Bus 123 leaves at {old}. Bus 278 {clause}."
                out = withdrawal.decide(bank, "278", body, forbidden, forbidden, {}).decision
                self.assertEqual((out.time, out.sources, out.reason), (live, (2,), "explicit withdrawal"))

    def test_no_inference_on_ambiguous_reports(self):
        base = "Bus 278 departs at 10:30 and no longer leaves at 10:00."
        for body in (base+" Cancelled.", base+" "+base, base+" Bus 278 leaves at 10:00.",
                     base.replace("departs at", "may depart at"), base[:-1],
                     base.replace("10:00", "10:30"), base.replace("10:00", "24:10"),
                     base.replace("no longer", "still"), base.replace(" and ", " or ")):
            out = withdrawal.decide(e.Memory(), "278", body, forbidden, forbidden, {})
            self.assertEqual(out.decision.status, "ABSTAIN", body)

    def test_structural_answer_respects_explicit_feedback(self):
        case = r.inspect("278", "Bus 278 departs at 11:30 and no longer leaves at 10:30.")
        for label in ("ABSTAIN", "10:30", "11:30"):
            bank = e.Memory().learn(case, raw(case), label)
            body = "Bus 821 departs at 15:00 and no longer leaves at 13:05."
            out = withdrawal.direct(bank, "821", body)
            if label == "11:30":
                self.assertEqual(out.time, "15:00")
            else:
                self.assertEqual((out.status, out.reason), ("ABSTAIN", "verified veto"))

    def test_unrelated_clause_does_not_trigger_withdrawal(self):
        body = "Bus 123 is no longer due at 09:00 but at 12:15. Bus 278 moved to 09:00 from 13:03."
        self.assertIsNone(withdrawal.direct(e.Memory(), "278", body))
        self.assertIsNone(withdrawal.direct(e.Memory(), "278", example().body))


class VerifiedRoles(unittest.TestCase):
    def example(self, i):
        return r.synthetic("had # replaced by #", str(400+i), f"05:{i:02}", f"06:{i:02}")

    def bank(self, n=6):
        memory = e.Memory()
        for i in range(n):
            case = self.example(i)
            memory = memory.learn(case, raw(case), case.clocks[1])
        return memory

    def test_six_independent_pairs_suffice(self):
        case = self.example(17)
        bank = self.bank()
        self.assertIsNone(verified.direct(self.bank(5), case.route, case.body))
        result = verified.decide(bank, case.route, case.body, forbidden, forbidden, {})
        self.assertEqual(result.decision.reason, "verified role")
        self.assertEqual(result.decision.time, "06:17")
        different = r.exchanged(case)
        self.assertEqual(verified.direct(bank, different.route, different.body).time, "05:17")

    def test_repeated_numbers_never_vote_twice_or_on_themselves(self):
        bank = self.bank(5)
        duplicate = r.synthetic("had # replaced by #", "926", "06:00", "05:00")
        repeated = bank.learn(duplicate, raw(duplicate), "05:00")
        case = self.example(28)
        self.assertIsNone(verified.direct(repeated, case.route, case.body))
        self.assertIsNone(verified.direct(self.bank(), duplicate.route, duplicate.body))

    def test_deferral_and_conflict_veto_unanimity(self):
        query, teacher = self.example(28), self.example(9)
        for value in ("ABSTAIN", teacher.clocks[0]):
            bank = self.bank().learn(teacher, raw(teacher), value)
            out = verified.decide(bank, query.route, query.body, forbidden, forbidden, {})
            self.assertEqual((out.decision.status, out.decision.reason), ("ABSTAIN", "verified veto"))

    def test_no_role_transfer_to_another_form(self):
        q = r.synthetic("will use # in place of #", "501", "06:28", "08:10")
        self.assertIsNone(verified.direct(self.bank(), q.route, q.body))
        out = verified.decide(self.bank(), q.route, q.body, None, forbidden, {})
        self.assertEqual(out.decision.status, "ABSTAIN")
