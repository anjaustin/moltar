"""Boundary checks for the supplemental evidence reader."""
import unittest

import remedy_cases
import wording


class Wording(unittest.TestCase):
    def setUp(self):
        self.q = "How many flags does the Hall have, and how many are striped?"
        self.first = "The Hall has 7 striped flags and 10 red flags."
        self.scope = "The red and striped groups together cover all flags at the Hall."
        self.common = "The groups have exactly 3 flags in common."
        self.docs = [self.first, self.scope+" "+self.common]

    def test_scope_and_overlap(self):
        for scope in (self.scope, "All flags at the Hall are covered by the striped and red groups.",
                      "All flags at the Hall belong to at least one of the red and striped groups."):
            for condition, total in ((self.common, 14), ("Exactly 2 flags belong to both groups.", 15),
                                     ("The groups are disjoint.", 17)):
                docs = [self.first, scope+" "+condition]
                result = wording.review(self.q, docs)
                self.assertEqual(result["facts"], {"total": total, "striped": 7})
                self.assertEqual(wording.review(self.q, docs[::-1], result["answer"])["action"], "keep")
                self.assertEqual(wording.review(self.q, docs, "The Hall has 3 flags.")["action"], "repair")

    def test_preserve_negation(self):
        for text in ("Of the 40 flags at the Hall, exactly 13 are not striped.",
                     "The Hall has 40 flags in total, exactly 13 of which are not striped."):
            for phrase, x in (("not ", 27), ("", 13)):
                docs = [text.replace("not ", phrase), "The inventory lists 30 hats."]
                self.assertEqual(wording.review(self.q, docs)["facts"], {"total": 40, "striped": x})

    def test_no_partial_matches(self):
        for docs in ([self.first, self.scope.replace(" all ", " most ")+" "+self.common],
                     [self.first, self.scope.replace("flags", "hats")+" "+self.common],
                     [self.first, self.scope.replace("Hall", "Yard")+" "+self.common],
                     [self.first, self.scope+" "+self.common.replace("flags", "tents")],
                     [self.first, self.scope+" "+self.common.replace("exactly", "at least")],
                     [self.first, self.scope+" The groups are not disjoint."],
                     [self.first, self.scope+" The groups are disjoint only on Tuesdays."],
                     [self.first, self.scope+" The groups are disjoint. "+self.common],
                     [self.first, self.scope+" "+self.common+" Those numbers were estimates."]):
            result = wording.review(self.q, docs, "A plausible but unverified draft.")
            self.assertEqual(result, {"action": "defer", "answer": None})

    def test_use_revised_total_only_with_an_explicit_revision(self):
        final = "The final total is 27 flags, of which 8 are striped."
        self.assertEqual(wording.review(self.q, [self.first, final])["action"], "defer")
        docs = [self.first, "Correction for the Hall: both counts are obsolete. "+final]
        self.assertEqual(wording.review(self.q, docs)["facts"], {"total": 27, "striped": 8})

    def test_invalid_interface(self):
        for args in ((None, self.docs), (self.q, "not a pair"), (self.q, [1, 2]), (self.q, self.docs, 3)):
            with self.assertRaises(ValueError):
                wording.review(*args)
        self.assertIsNone(wording.review(self.q, [])["answer"])

    def test_unverified_text_is_not_a_verified_answer(self):
        case = remedy_cases.regressions()[3]
        for docs in (case["docs"], case["docs"][::-1]):
            for draft in (None, "The Depot has 9 blue cartons.", "The Depot has 13 cartons."):
                self.assertEqual(wording.review(case["question"], docs, draft),
                                 {"action": "defer", "answer": None})
