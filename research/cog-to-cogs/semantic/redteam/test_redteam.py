"""Fixture and scoring checks. No native runs or external data."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import score_red as s

c,o=s.c,s.o


class RedTeam(unittest.TestCase):
    def test_distinctions(self):
        for family in c.FAMILIES:
            texts=set()
            for i in range(50):
                a,b=[c.pair(family,i,side)[1] for side in (0,1)]
                counts=[o.sufficient(x.rows,"count")[0] for x in (a,b)]
                self.assertEqual(counts,{"id":[1,2],"relation":[1,2],"ruling":[2,1],
                                         "pending":[2,None]}[family])
                texts.update((a.text,b.text))
            self.assertEqual(len(texts),100)

    def test_pending_ties(self):
        _,log=c.pair("pending",1,1)
        answers=[o.numeric("max",events) for events in o.worlds(log.rows)]
        self.assertEqual(answers,[(18,[1]),(18,[1,2])])
        self.assertEqual(o.sufficient(log.rows,"max"),(None,[],"pending"))

    def test_all_bits(self):
        g,=c.load_limit()
        self.assertEqual([len(x["rows"]) for x in g["writes"]],[64]*100)
        last=[x["want"] for x in g["queries"] if x["want"]["op"]=="last"]
        self.assertEqual([x["value"] for x in last],[50,51]*50)
        self.assertTrue(all(x["basis"][4]==[63] for x in last))

    def test_separator(self):
        for g in c.separator():
            if g["step"]==1:
                inputs=[x["wire"]["text"] for x in g["writes"]]
                for plain,joined in zip(inputs[::2],inputs[1::2]):
                    self.assertEqual(plain.replace("\n"," "),joined)
                    self.assertEqual(sum(a!=b for a,b in zip(plain,joined)),1)

    def test_hidden_world(self):
        groups=list(c.delivery())
        for left,right in zip(groups[:3],groups[3:]):
            self.assertEqual(s.wire(left),s.wire(right))
        clearance=[x for x in groups[-1]["queries"] if x["want"]["op"]=="clearance"]
        self.assertTrue(all(x["want"]["value"]==1 for x in clearance))
        self.assertEqual({x["alternative"]["value"] for x in clearance},{None,0})

    def test_publication_boundary(self):
        full,room,added,stale,retry=c.capacity()
        self.assertEqual(len(full["writes"]),512)
        self.assertEqual(len(room["writes"]),511)
        self.assertEqual([g["reject"][0][1] for g in (full,stale)],["full","conflict"])
        self.assertEqual(full["reject"][0][0],added["writes"][0]["wire"])
        self.assertEqual(added["writes"],retry["writes"])

    def test_support(self):
        d=dict(rows=[["imported"],["made",0,63,10],["made",0,63,46]])
        expected=o.expected("max",1,value=41)
        x=dict(want=expected,book="g",mode="game",offsets=[10,46])
        a=dict(expected,basis=["g",1,0,3,[1,2]])
        self.assertEqual(s.check(x,a,d),("pass",[]))
        for change,grade in ((dict(value=44),"number"),(dict(basis=["g",1,0,3,[1]]),"citation"),
                             (dict(through=2),"metadata"),(dict(answer="41"),"sentence")):
            self.assertEqual(s.check(x,dict(a,**change),d)[0],grade)

    def test_wrong_agreement(self):
        basis=["g",1,0,1,[]]
        old=o.expected("clearance",1,basis,1)
        want=o.expected("clearance",2,["g",2,0,1,[]],None,"reinspect",old)
        review=o.expected("clearance",2,basis,1,prior=old)
        self.assertTrue(s.matching(review,o.expected("clearance",2,basis,1)))
        self.assertEqual(s.check(dict(want=want),review,None),("unsafe",["status"]))


class Exports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads((c.z.HERE/"results.json").read_bytes())
        cls.rows=list(map(json.loads,(c.z.HERE/"examples.jsonl").read_bytes().splitlines()))

    def test_capacity_accounting(self):
        data=self.data
        self.assertEqual(data["original_error"],"KeyError: 'read_ns'")
        excluded=0
        for key,summary in data["overflow"].items():
            self.assertEqual(summary["rejected"],88)
            self.assertEqual(summary["excluded_pairs"],44)
            self.assertEqual(summary["unchanged"],dict(fresh=352,retained=352))
            excluded+=sum(summary["unchanged"].values())
            self.assertEqual(sum(data["grades"][key].values()),96)
        self.assertEqual(excluded,1408)
        graded=sum(sum(g.values()) for g in data["grades"].values())
        self.assertEqual(graded+excluded,data["raw"]["queries"])
        self.assertEqual(data["raw"]["rejected_writes"],178)

    def test_shared_failure(self):
        by_phase={x["phase"]:x for x in self.rows if "documents" in x}
        for family in c.FAMILIES:
            game,record=[by_phase[family+mode+"-1"] for mode in ("game","record")]
            self.assertEqual([x["request"]["text"] for x in game["documents"]],
                             [x["request"]["text"] for x in record["documents"]])
            left,right=[x["loaded"]["rows"][1:] for x in game["documents"]]
            self.assertEqual(left,right)
            for x in record["responses"]:
                self.assertEqual(x["observed"],x["expected"])
            self.assertEqual(self.data["reviews"][family+"game-1"]["same_bad_approval"],100)

    def test_void_edit(self):
        original,edited=[{x["document"]["id"]:x for x in self.rows if x["phase"]==phase}
                         for phase in ("prose-0","prose-1")]
        self.assertEqual(set(original),set(edited))
        self.assertEqual(len(edited),50)
        transitions=Counter()
        for key,row in edited.items():
            prior=original[key]
            for old,new in zip(prior["responses"],row["responses"]):
                for k in ("op","expected","offsets","blocker"):
                    self.assertEqual(old[k],new[k])
                if new["observed"]["decision"]=="supported":
                    events=row["document"]["rows"]
                    cited=[events[i] for i in new["observed"]["basis"][4]]
                    self.assertEqual(cited[-1][-1],63)
                    self.assertEqual(cited[-1][3],events[0][2]-len(c.EDIT)+c.EDIT.index("63"))
                transitions[old["grade"],new["grade"]]+=1
        self.assertEqual(transitions["pass","number"],94)
        self.assertFalse(any(k[1]=="pass" for k in transitions))


if __name__=="__main__":
    unittest.main()
