"""Controls for the key-blind comparator, construction and observed failures."""
from collections import Counter
from itertools import product
import json
import unittest

import courier_study as courier
from conflict import minimum_errors
import distinction as d
import relation
import switch
import switch_study as s


class TestRelation(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(relation.compare("A","A",True),"collapsed")
        self.assertEqual(relation.compare("A","B",False),"unstable")
        self.assertEqual(relation.compare("B","A",True),"consistent")
        self.assertEqual(relation.compare("A","A",False),"consistent")
        for flip in (True,False):
            self.assertEqual(relation.compare(None,None,flip),"defer")
            self.assertEqual(relation.compare("A",None,flip),"defer")
            for left,right in product((0,1),repeat=2):
                self.assertEqual(relation.compare(left,right,flip),relation.compare(1-left,1-right,flip))

    def test_decision(self):
        names = ("Knoll","Moss")
        for sentence in ("Knoll or Moss.", "Knolls.", "Neither.", "Moss. Unknown.", "", "?!"):
            self.assertIsNone(relation.decision(sentence,names))
        self.assertEqual(relation.decision("Knoll or Moss? MOSS.",names),"moss")
        # A word detector alone cannot interpret negation.
        self.assertEqual(relation.decision("It isn't Moss.",names),"moss")

    def test_blind_projection(self):
        self.assertEqual(d.orientation([[2],[2]]*10,True),dict(positive=0,negative=0,ties=10,at_least=512))
        a = [[1,2],[0,3]]*10
        self.assertEqual(d.orientation(a,True),dict(positive=10,negative=0,ties=0,at_least=1))
        self.assertEqual(d.orientation(a,True),d.orientation(a[::-1],True))

    def test_pairs_and_ledger(self):
        p = d.HERE/"distinction.jsonl"
        self.assertEqual(d.sha(p),"99df3f837ef23726d974bfe479667f49e5fe8f9e70f728bd81ad1b47a860cb0d")
        rows = list(map(json.loads,p.read_bytes().splitlines()))
        self.assertEqual(len(rows),40)
        flags = Counter()
        for c,r in zip(d.cases(),rows):
            self.assertEqual({k:r[k] for k in c},c)
            self.assertEqual(d.natural.sheet_key(c,r["draft"])[0],r["key"])
            self.assertEqual(r["decision"],relation.decision(r["draft"],d.FAMILIES[r["family"]][2]))
        for i,j,flip in d.contrasts():
            a,b = rows[i],rows[j]
            expected = (a["value"]%2 != b["value"]%2 if a["family"]=="tour" else
                        (a["value"]<15) != (b["value"]<15))
            self.assertEqual(flip,expected)
            state = relation.compare(a["decision"],b["decision"],flip)
            flags[state,sum(r["grade"]=="S" for r in (a,b))] += 1
        self.assertEqual(flags,{("collapsed",1):20,("consistent",0):10,("consistent",2):10})

    def test_held_out_transfer(self):
        cases = list(map(json.loads,(d.HERE/"manifold.jsonl").read_bytes().splitlines()))
        records = d.transfer([r["draft"] for r in cases])
        self.assertEqual(len(records),60)
        grades = [r["grade"] for r in cases]
        for flip,flag,clear in ((True,[2,4,0],[4,6,14]), (False,[4,3,1],[3,0,19])):
            counts = d.evaluate([r for r in records if r["flip"] == flip],grades,"literal")
            self.assertEqual(counts,dict(flag=flag,consistent=clear,defer=[0,0,0]))

    def test_reject_unproven_transforms(self):
        self.assertEqual(len(s.rejected()),17)
        for q,docs in s.rejected():
            self.assertIsNone(switch.construct(q,docs))
            self.assertIsNone(switch.construct(q,docs[::-1]))

    def test_one_request(self):
        for q, a, b in s.fixtures():
            names,views = switch.construct(q,[a,b])
            self.assertEqual(views[0],[a,b])
            self.assertEqual(switch.construct(q,[b,a]),(names,[v[::-1] for v in views]))
            self.assertEqual(len(set(map(tuple,views))),4)
            for i in (0,1):
                x,y = names[i],names[1-i]
                self.assertEqual(switch.monitor(names,[x,y,y,x])["state"],"consistent")
                self.assertEqual(switch.monitor(names,[x,x,y,y])["state"],"flag")
                self.assertEqual(switch.monitor(names,[x,y,y,"?"])["state"],"defer")
                self.assertEqual(switch.monitor(names,[x,x,y,"?"])["state"],"flag")
            with self.assertRaises(ValueError):
                switch.monitor(names,names)

    def test_switch_ledger(self):
        p = d.HERE/"switch_results.jsonl"
        self.assertEqual(d.sha(p),"09d19c7b5dd4493ede52b52125c29bf52333d94fecffb4a3568f2a928accc329")
        rows = list(map(json.loads,p.read_bytes().splitlines()))
        self.assertEqual(len(rows),14)
        for anchor,r in zip(s.fixtures(),rows):
            self.assertEqual(anchor,[r["question"],*r["docs"]])
            names,_ = switch.construct(r["question"],r["docs"])
            self.assertEqual(switch.monitor(names,r["answers"]),r["decision"])
            self.assertEqual(switch.monitor(names,r["answers"],True)["checks"],r["literal"])
        record = s.score(rows[2:],[r["grades"] for r in rows[2:]],"decision")
        self.assertEqual(record["summary"]["flag"],5)
        self.assertEqual(record["summary"]["defer"],7)
        self.assertEqual(record["summary"]["flag_correct_original"],2)
        self.assertEqual(record["summary"]["correct_squares"],0)
        self.assertEqual([sum(r["grades"].count("S") for r in rows[i:i+4]) for i in (2,6,10)],[4,3,10])
        self.assertEqual(rows[7]["decision"]["state"],"flag")
        self.assertEqual(rows[7]["literal"],["consistent"]*3)

    def test_two_possible_orientations(self):
        self.assertEqual(courier.exhaustive(),dict(flag=50,defer=29,consistent=2))
        names = ("Iris","Jack")
        for truth in (["iris","jack","jack","iris"],["jack","iris","iris","jack"]):
            for values in product(["iris","jack",None],repeat=4):
                result = minimum_errors(names,values)
                actual = sum(x is not None and x!=y for x,y in zip(values,truth))
                self.assertLessEqual(result["bound"],actual)
                inv = tuple({"iris":"jack","jack":"iris",None:None}[x] for x in values)
                self.assertEqual(minimum_errors(names,inv),result)
            self.assertEqual(minimum_errors(names,truth),dict(bound=0,state="consistent"))
        self.assertEqual(minimum_errors(names,["jack"]*4),dict(bound=2,state="flag"))
        for bad in ([],["iris"]*5,["unknown"]*4):
            with self.assertRaises(ValueError):
                minimum_errors(names,bad)
        with self.assertRaises(ValueError):
            minimum_errors(("Jack","jack"),["jack"]*4)

    def test_unreadable_anchor(self):
        original,count = courier.predict(["Iris","Jack"],["No name.","Iris.","Jack.","Jack."])
        self.assertEqual(original["state"],"defer")
        self.assertEqual(count,dict(bound=1,state="flag"))
        self.assertEqual(minimum_errors(["Iris","Jack"],[None]*4),dict(bound=0,state="defer"))

    def test_courier_ledger(self):
        p = d.HERE/"courier_results.jsonl"
        self.assertEqual(d.sha(p),"f22fa50efc9c14f900ea9765e79881a5b545af8784411538648d956396f4f8f9")
        rows = list(map(json.loads,p.read_bytes().splitlines()))
        self.assertEqual(len(rows),16)
        for fixture,r in zip(courier.groups(),rows):
            self.assertEqual(r["docs"],fixture["views"][0])
            self.assertEqual(r["question"],fixture["question"])
            self.assertEqual(courier.predict(fixture["names"],r["answers"]),(r["decision"],r["count"]))
            self.assertEqual(r["count"]["bound"],r["grades"].count("C"))
            self.assertEqual([v is None for v in r["decision"]["values"]],[m=="M" for m in r["grades"]])
        summary = courier.evaluate(rows,[r["grades"] for r in rows])
        self.assertEqual(summary["original"]["summary"]["correct_squares"],0)
        self.assertEqual(summary["count"],dict(flag=10,defer=6,failures=33,lower_bound=15,violations=0,
                                              flag_correct_original=4,consistent_failure=0,consistent_success=0,
                                              false_flag=0,deferred_failure=6))
        self.assertEqual(summary["all_pairs"],dict(flag_1=34,consistent_2=23,consistent_0=5,
                                                  defer_0=21,defer_1=13))


if __name__=="__main__":
    unittest.main()
