"""Small examples, a separate count of continuations and the complete export."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounds as b


class Bounds(unittest.TestCase):
    def test_stability(self):
        rows = [("tie",40,(1,)), ("tie",40,(1,2)),
                ("open",1,(1,)), ("open",None,None),
                ("same",0,()), ("same",0,())]
        self.assertEqual(b.ceilings(rows), dict(classes=3, requests=6,
                                               stable_values=4, stable_with_witnesses=2))

    def test_byte_boundaries(self):
        data = "ø|score. score. void".encode()
        inside, outside = b.slices(data, [("made",3,8), ("made",10,15)])
        self.assertEqual(inside,(b"score",b"score"))
        self.assertEqual(outside,("ø|".encode(),b". ",b". void"))

    def test_partial_states(self):
        states = set(b.partial_states(3))
        self.assertEqual(len(states),27)
        for decisions in product((None,0,1),repeat=3):
            known = sum(1<<i for i,d in enumerate(decisions) if d is not None)
            completions = [m for m in range(8)
                           if all(d is None or (m>>i)&1 == d for i,d in enumerate(decisions))]
            self.assertIn((known,sum(1<<m for m in completions)),states)

    def test_certificates_and_guarantees(self):
        # Two optional plays. A single ruling always settles at least one
        # threshold; count needs both. Histograms count completed worlds.
        values = [(False,True,True,True), (False,False,False,True), (0,1,1,2)]
        hist, ordered, upper, one = b.profile(2,tuple(map(b.equal_sets,values)))
        self.assertEqual(hist,[[0,3,1],[0,3,1],[0,0,4]])
        self.assertEqual(upper,[0,1,3])
        self.assertEqual(list(map(min,ordered)),upper)
        self.assertEqual(one[0,1],(0,))
        self.assertEqual(one[1,0],(1,))

    def test_equal_answers_can_hide_identity(self):
        events = [[],[(3,40)],[(4,40)],[(3,40),(4,40)]]
        totals, pair, depth, differences = b.future(events,[(0,1,1,2),(0,40,40,80)],[3,4])
        self.assertEqual(totals["ambiguous_worlds"],2)
        self.assertEqual(totals["undetermined"],4)
        self.assertEqual(totals["count_witness_classes"],4)
        self.assertEqual(pair["new_counts"],[0,1])
        self.assertEqual((depth,differences),(1,{3}))

    def test_membership_queries(self):
        # Individual questions can require more than a balanced binary search.
        self.assertEqual(b.additional_questions((0,1,2,4)),3)
        self.assertEqual(b.additional_questions((0,1,2,3)),2)

    def test_first_score_updates(self):
        # Play 09 is the first sure score after the eight optional ones.
        # The threshold of 29 cites every confirmed optional play. In this
        # inventory its IDs, pending count and first-score decision determine
        # all 13 current responses. Count changes without the reference reader.
        def signature(row):
            made = tuple(i for i, status in enumerate(row) if status == "+")
            first = next((i for i, status in enumerate(row) if status != "-"), 9)
            settled = first if first == 9 or row[first] == "+" else None
            return made, row.count("?"), settled

        rows = {row: signature(row) for row in product("+-?", repeat=8)}
        changes = defaultdict(list)
        for row, current in rows.items():
            for i, status in enumerate(row):
                if status == "?":
                    for verdict in "+-":
                        result = rows[row[:i] + (verdict,) + row[i+1:]]
                        changes[current, i, verdict].append(result[2])
        export = json.loads((b.HERE/"results.json").read_bytes())["pending"]["continuations_g0"]
        self.assertEqual(len(rows), export["states"])
        self.assertEqual(len(set(rows.values())), export["present_classes"])
        self.assertEqual(max(Counter(rows.values()).values()), export["largest_class"])
        self.assertEqual(sum(map(len, changes.values())), export["transitions"])
        n = sum(len(group) for group in changes.values() if len(set(group)) > 1)
        self.assertEqual(n, export["ambiguous"])
        self.assertEqual({"first": n}, export["affected_questions"])

    def test_export(self):
        result = b.analyze(b.DEFAULT if b.DEFAULT.exists() else None)
        encoded = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
        self.assertEqual(encoded, (b.HERE/"results.json").read_bytes())


if __name__=="__main__":
    unittest.main()
