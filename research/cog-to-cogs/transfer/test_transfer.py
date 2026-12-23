"""Assertions over sealed full answers. No model, filesystem writes or ADB."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import io
from itertools import product
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import recount
import copy_test
import consistency
import delivery
import year_audit
import years


class Consistency(unittest.TestCase):
    def test_year_roles(self):
        q = "In what year did Zara defeat Abel?"
        for text in ("Zara defeated Abel","Abel defeated Zara","Zara was defeated by Abel"):
            self.assertEqual(years.predict(q,f"In 1984, {text}."),["1984"]*3)
        self.assertEqual(years.predict(q,"Abel defeated Zara in 1984. Zara defeated Abel in 1994."),[""]*3)
        self.assertEqual(years.predict(q,"Zara did not defeat Abel in 1984.")[-1],"")

    @unittest.skipUnless((years.OUT/"records.lock").exists(),"year observations required")
    def test_year_agreement(self):
        dates,answers = year_audit.verify()
        for i,year in (("5a79e4bf17ab25001a8a0186","1891"),("5a78822bb73996001af5a6b7","1834"),
                       ("5ad3cb62604f3c001a3ff112","1849"),("5728f9342ca10214002dab55","1882")):
            self.assertEqual(dates[i][1],year)
            self.assertEqual(answers[i],year)
        i = "572741aaf1498d1400e8f540"
        self.assertEqual(answers[i],"1954")
        self.assertEqual(dates[i][1:],["1953","1953"])

    def test_ceiling(self):
        rows = [("a","","",["1907"]),("b","","",[]),("c","","",["1908"]),("d","","",[])]
        dates = {i:["","1907",""] for i in "abcd"}
        outputs = dict(a="UNKNOWN",b="UNKNOWN",c="1907",d="1907")
        self.assertEqual(year_audit.ceiling(rows,dates,outputs)[:2],(2,1))
        with redirect_stdout(io.StringIO()):
            tally = years.score(rows,dates,outputs,True)
        self.assertEqual(tally["agree-overlap"]["impossible proposal"],1)
        self.assertEqual(tally["agree-overlap"]["pairs"],0)
        self.assertEqual(tally["model"]["unknown"],1)

    def test_capacity(self):
        self.assertEqual(consistency.capacity([["a","a"],["b"],[]]),1)
        self.assertEqual(consistency.capacity([["A"],[]],True),1)
        self.assertEqual(consistency.capacity([["a","b"],["b","c"],["a","c"]]),2)
        self.assertEqual(consistency.capacity([["Ada."],["Ada"],[]],True),2)
        self.assertEqual(consistency.capacity([[],[],["x"]]),2)

    def test_duplicates(self):
        a = ("a","Same?","A"*8192,["A"])
        b = ("b",*a[1:3],[])
        group, = consistency.duplicates([a,b])
        self.assertEqual((group["answerable"],group["exact"],group["normalized"]),(1,1,1))
        with self.assertRaises(AssertionError):
            list(consistency.duplicates([a,a]))
        with self.assertRaises(AssertionError):
            list(consistency.duplicates([("a","Q","A\nB",[]),("b","Q","A B",[])]))


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = recount.ledgers()

    def test_ledger(self):
        with redirect_stdout(io.StringIO()):
            recount.check(self.rows)

    def test_fallback_bounds(self):
        # Check every labeling of four requests with a repeated input,
        # comparing the count-based calculation with the eight actual rules.
        inputs = [0,0,1,2]
        for labels in product("CUO",repeat=4):
            out = []
            for mask in range(8):
                count = Counter(v for k,v in zip(inputs,labels) if mask>>k&1)
                out.append(tuple(count[g] for g in "CUO"))
            maximum = max(c for c,u,o in out if not (u or o))
            required = min((u,o) for c,u,o in out if c==labels.count("C"))
            self.assertEqual(delivery.bounds(zip(inputs,labels)),(3,out[-1],maximum,required))

    def test_deferred_drafts(self):
        for dev in recount.SYSTEMS:
            results = delivery.rejected(self.rows,dev)
            self.assertEqual([x[1] for x in results],[(0,3,1),(0,8,0),(0,8,0),(1,1,0)])
        bad = deepcopy(self.rows)
        bad[238]["host"]["grade"] = "C"
        with self.assertRaises(AssertionError):
            delivery.rejected(bad,"host")

    @unittest.skipUnless((recount.RAW.parent/"transfer-diagnostic/records.lock").exists(),"diagnostic records required")
    def test_fallback_collisions(self):
        self.assertEqual(delivery.manifold(),[(2,(38,48,1),0,(44,1)),(21,(38,48,1),8,(32,1)),
                                              (71,(38,48,1),34,(3,0))])

    def test_grades(self):
        for system in recount.SYSTEMS:
            for start,correct,omitted,pairs in ((0,46,0,16),(100,39,2,10)):
                block = self.rows[start:start+100]
                grades = [row[system]["grade"] for row in block]
                self.assertEqual(grades.count("C"),correct)
                self.assertEqual(grades.count("O"),omitted)
                self.assertEqual(sum(a==b=="C" for a,b in zip(grades[::2],grades[1::2])),pairs)
                verified = [row[system]["reply"]["verification"] for row in block]
                self.assertTrue(all(v["decision"]!="defer" for v in verified))

    def test_prior_losses(self):
        for system in recount.SYSTEMS:
            verified = {r["case"]["i"]:r[system]["reply"]["verification"] for r in self.rows[200:232]
                        if r["case"]["grade"]=="C"}
            self.assertEqual(set(verified),{200,202,205,206,209,213,214,215,217,220,221,229})
            self.assertEqual(Counter(v["decision"] for v in verified.values()),{"keep":8,"replace":3,"qualify":1})
            self.assertEqual(verified[215]["reason"],"missing")
            self.assertFalse(verified[215]["passage_ids"] or verified[215]["history_ids"])
            self.assertEqual(verified[220]["history_ids"],[0])
            self.assertEqual(verified[220]["passage_ids"],[])
            sourced = self.rows[232][system]["reply"]
            self.assertEqual(sourced["verification"]["passage_ids"],[0])
            self.assertEqual(sourced["response"],self.rows[215][system]["draft"])

    def test_corruption(self):
        for i,field,new in ((1,"snapshot",""),(2,"prompt",""),(3,"ids",[7]),
                            (4,"draft",""),(4,"grade","U"),(5,"key",""),(3,"first",0),
                            (6,"native",0),(7,"compare",-1),(3,"complete",0),
                            (1,"reply.response","yes"),(1,"reply.stored",False),
                            (1,"reply.passage_ids",[0,0]),(2,"reply.verification.mode","shadow"),
                            (1,"reply.verification.passage_ids",[]),(215,"reply.verification.decision","keep")):
            rows = self.rows.copy()
            rows[i] = deepcopy(rows[i])
            obj = rows[i]["phone"]
            *parts,key = field.split(".")
            for name in parts:
                obj = obj[name]
            obj[key] = new
            with self.subTest(case=i,field=field),self.assertRaises(AssertionError):
                recount.check(rows)

    @unittest.skipUnless((recount.RAW/"records.lock").is_file(),"raw observations required")
    def test_recount(self):
        self.assertEqual(self.rows,list(recount.compact()))

    def test_quote_scope(self):
        edits = copy_test.edits
        self.assertEqual(edits("Who left?","A. Iris went. End.","Iris"),
                         ["A. Velorin went. End.","A. Neraval went. End.","A. End."])
        for q,p,s in (("Who left?","Iris left. Iris returned.","Iris"),
                      ("Where is IRIS?","Iris left.","Iris"),("Who?","Irises.","Iris"),
                      ("What?","One. Two.","One. Two"),("Who?","UNKNOWN.","UNKNOWN")):
            self.assertEqual(edits(q,p,s),[])

    @unittest.skipUnless((copy_test.OUT/"records.lock").exists(),"quote recordings required")
    def test_quote_controls(self):
        root = copy_test.OUT
        self.assertEqual(copy_test.prose.digest(root/"records.lock"),
                         "361e6e93132713fe4b575a890f23b8e12cb10be9ac49a760bf8e54a59e504290")
        for key,h in copy_test.prose.load(root/"records.lock").items():
            self.assertEqual(copy_test.prose.digest(root/key),h)
        trials = list(map(copy_test.json.loads,(root/"copy-probe.jsonl").read_bytes().splitlines()))
        self.assertEqual(len(trials),121)
        edits = [bytes.fromhex(v[-1]).decode() for v in trials if v[0]=="5ad4da795b96ef001a10a3e7"]
        self.assertEqual(edits,["Pawiak","Velorin","Neraval","Warsaw Citadel"])
