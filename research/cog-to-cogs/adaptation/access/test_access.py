"""Grammar, permutation, score invariance, fallback and paired-decision tests."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations, product
from math import fsum
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import access_tables as g
import replication as r
from access_tables import a,d,e
from displays import b,f


def perfect(z):
    return {u:{v:0. if (u,v) in z["facts"] else -6. for v in set(z["times"])} for u in set(z["ids"])}


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boards,cls.scored,cls.free = d.panels()

    def test_lock(self):
        self.assertEqual(d.locked(),"a88e894e70cfa08f194e1fba96d03b95e9d94b510e9da1d5d83c2ebacfef2be3")
        self.assertEqual(len(self.boards),1152)
        self.assertEqual(sum(len(r["options"]) for r in self.scored),21888)
        self.assertEqual(Counter(r["variant"] for r in self.free),
                         dict(dict.fromkeys(d.VARIANTS,144),rules=2112))
        for panel in (self.scored,self.free):
            self.assertEqual(len({r["prompt"] for r in panel}),len(panel))

    def test_body_and_gold(self):
        e.check_design(self.boards,self.scored,self.free)
        for r in self.scored+self.free:
            ids = re.findall(d.ID,r["prompt"])
            times = re.findall(d.CLOCK,r["prompt"])
            z = self.boards[r["index"]]
            self.assertEqual(ids[-1],r["query"])
            self.assertEqual(sorted(zip(ids[:-1],times)),sorted(z["facts"]))
            if "rotation" in r:
                self.assertEqual(list(zip(ids[:-1],times)),b.rotate(z["facts"],r["rotation"]))
            if "gold" in r:
                self.assertEqual(r["gold"],e.literal(r["prompt"]))

    def test_strata(self):
        unique = [z for z in self.boards if z["style"]=="prose" and z["side"]==0 and z["kind"]=="unique"]
        self.assertEqual(len({v for z in unique for v in z["times"]}),144)
        self.assertEqual(len({v for z in unique for v in z["gold"]}),192)
        for z in unique:
            j = z["block"]
            self.assertEqual(len({v[:2] for v in z["times"]}),1 if j%2 else 3)
            self.assertEqual(sum(v.endswith((":00",":30")) for v in z["times"]),j//2%2)

    def test_pair_marginals(self):
        for style in d.STYLES:
            rows = [z for z in self.boards if z["style"]==style]
            outcomes = Counter()
            for u,v in zip(rows[::2],rows[1::2]):
                self.assertEqual([t for _,t in u["facts"]],[t for _,t in v["facts"]])
                self.assertEqual(u["ids"],v["ids"])
                self.assertNotEqual(sorted(u["facts"]),sorted(v["facts"]))
                for key,val in u["gold"].items():
                    self.assertIn(key,v["gold"])
                    if val!=v["gold"][key]:
                        outcomes[u["kind"]]+=1
                    else:
                        outcomes["absent" if val=="UNKNOWN" else "stable"]+=1
                if u["kind"]=="repeat":
                    request = next(k for k in u["ids"] if u["ids"].count(k)==2)
                    self.assertEqual(sum(x["gold"][request]=="CONFLICT" for x in (u,v)),1)
                    self.assertEqual(sorted(len(set(x["facts"])) for x in (u,v)),[2,3])
            self.assertEqual(outcomes,dict(unique=144,shared=96,repeat=96,stable=48,absent=144))

    def test_label_substitution(self):
        for board,similar in zip(self.boards[1::4],self.boards[3::4]):
            self.assertEqual((board["style"],similar["style"]),("board","similar"))
            self.assertEqual(len({u[:3] for u in similar["gold"]}),1)
            self.assertTrue(all(len(u)==4 for u in similar["gold"]))
            x,y = [d.ask(z["facts"],z["style"],z["absent"]) for z in (board,similar)]
            self.assertEqual(re.sub(d.ID,"#",x),re.sub(d.ID,"#",y))
            self.assertEqual(sorted(board["gold"].values()),sorted(similar["gold"].values()))

    def test_endpoints(self):
        for r in self.free:
            if r["variant"] in (0,31):
                ids,times = zip(*self.boards[r["index"]]["facts"])
                old = b.prompt(list(ids),list(times),r["query"],r["variant"]==31)
                self.assertEqual(r["prompt"],old["prompt"])
        facts = self.boards[0]["facts"]
        q = facts[0][0]
        raw,board = [d.ask(facts,v,q) for v in (0,31)]
        self.assertEqual(d.ask(facts,"prose lines",q),raw.replace(". ",".\n"))
        self.assertEqual(d.ask(facts,"prose header",q),"Departure board:\n"+raw)
        self.assertEqual(d.ask(facts,"no header",q),board.split("\n",1)[1])
        self.assertEqual(d.ask(facts,"no pipe",q),board.replace(" | "," "))
        header,*lines,question = board.splitlines()
        self.assertEqual(d.ask(facts,"flat rows",q),"\n".join((header," ".join(lines),question)))

    def test_oracle_and_blank(self):
        for z in self.boards:
            got = a.recover(z["ids"],z["times"],[perfect(z)]*3)
            for key,gold in z["gold"].items():
                for method in ("match","rotate","agree"):
                    self.assertEqual(a.answer(got,method,key),gold)
                self.assertEqual(a.answer(got,"bags",key),"UNKNOWN" if key==z["absent"] else None)

    def test_exposed_inputs(self):
        original = f.read(d.PARENT/"baseline.jsonl")["runs"][0]["scores"]
        panels = b.panels()
        for k,expected in (("familiar",285),("rewrite",274)):
            hits = 0
            for i in range(0,len(original[k]),3):
                rows = panels[k][i:i+3]
                opts = rows[0]["candidates"]
                mat = {r["query"]:dict(zip(opts,map(sum,scores)))
                       for r,scores in zip(rows,original[k][i:i+3])}
                centered = a.independent(mat,True)
                hits += sum(centered[r["query"]]==r["gold"] for r in rows)
            self.assertEqual(hits,expected)


class Readout(unittest.TestCase):
    ids = ["a","b","c"]
    times = ["x","y","z"]

    def matrix(self,order):
        return {u:{v:0. if v==winner else -4. for v in self.times} for u,winner in zip(self.ids,order)}

    def test_multiset_edges(self):
        for ids,values,size in (("abc","xyz",6),("abc","xxy",3),("aab","xxy",2),("aab","xyz",3)):
            edge = a.allocations(ids,values)
            self.assertEqual(len(edge),size)
            for candidate in edge:
                self.assertEqual(len(candidate),3)
                self.assertEqual(Counter(k for k,_ in candidate),Counter(ids))
                self.assertEqual(Counter(t for _,t in candidate),Counter(values))

    def test_same_inventories_distinct_answers(self):
        duplicate = {"a":{"x":-1,"y":-5},"b":{"x":-9,"y":-2}}
        conflict = {"a":{"x":-1,"y":-1},"b":{"x":-2,"y":-9}}
        for mat,truth in ((duplicate,{"a":"x","b":"y"}),(conflict,{"a":"CONFLICT","b":"x"})):
            result = a.recover("aab","xxy",[mat]*3)
            self.assertEqual(result["rotate"],truth)
            self.assertEqual(result["bags"],{"a":None,"b":None})
            self.assertEqual(a.answer(result,"rotate","c"),"UNKNOWN")

    def test_common_time_bias(self):
        m = self.matrix(self.times)
        biased = {u:{v:score-40*j for j,(v,score) in enumerate(r.items())} for u,r in m.items()}
        out = a.recover(self.ids,self.times,[biased]*3)
        self.assertEqual(out["raw"],dict.fromkeys(self.ids,"x"))
        for k in ("center","recenter","match","rotate","agree"):
            self.assertEqual(out[k],dict(zip(self.ids,self.times)))

    def test_invariance_to_unpaired_order(self):
        matrix = self.matrix("yzx")
        expected = a.recover(self.ids,self.times,[matrix]*3)
        for ids in permutations(self.ids):
            for values in permutations(self.times):
                self.assertEqual(a.recover(ids,values,[matrix]*3),expected)

    def test_row_and_column_offsets(self):
        m = self.matrix("zxy")
        changed = {u:{v:s-50*i-88*j for j,(v,s) in enumerate(row.items())}
                   for i,(u,row) in enumerate(m.items())}
        self.assertEqual(a.recover("abc","xyz",[changed]*3)["match"],dict(a="z",b="x",c="y"))

    def test_disagreement_abstains(self):
        left,right = self.matrix("xyz"),self.matrix("yxz")
        out = a.recover("abc","xyz",[right,left,left])
        self.assertEqual(out["match"],dict(a="y",b="x",c="z"))
        self.assertEqual(out["rotate"],dict(a="x",b="y",c="z"))
        self.assertEqual(out["agree"],dict(a=None,b=None,c="z"))
        for mats in permutations([right,left,left]):
            self.assertEqual(a.recover("abc","xyz",mats)["rotate"],out["rotate"])

    def test_agreement_on_one_id_can_differ_from_pooled_solution(self):
        # All three winning assignments give a the same answer, but they differ on b and c.
        scores = [[[-1,0,-2],[0,0,-1],[-4,-1,-2]],
                  [[-4,0,-4],[-4,-1,0],[-2,0,-4]],
                  [[-2,-3,-3],[-1,-4,-3],[-4,-4,-3]]]
        matrices = [{k:dict(zip("xyz",row)) for k,row in zip("abc",m)} for m in scores]
        out = a.recover("abc","xyz",matrices)
        self.assertEqual(out["agree"],dict(a="y",b=None,c=None))
        self.assertEqual(out["rotate"],dict(a="x",b="z",c="y"))

    def test_tie_keeps_shared_decisions(self):
        m = self.matrix("xyz")
        m["a"]["y"]=m["b"]["x"]=0.
        result = a.recover("abc","xyz",[m]*3)
        self.assertEqual(result["rotate"],dict(a=None,b=None,c="z"))
        self.assertIsNone(a.answer(result,"rotate","a"))
        self.assertEqual(a.answer(result,"rotate","absent"),"UNKNOWN")

    def test_malformed_data(self):
        for bad in (float("nan"),float("inf"),-float("inf")):
            m = self.matrix("xyz")
            m["b"]["x"] = bad
            with self.assertRaises(AssertionError):
                a.recover("abc","xyz",[m]*3)
        for ids,times in (("ab","xyz"),("abc","xxz"),("abd","xyz")):
            with self.assertRaises(AssertionError):
                a.recover(ids,times,[self.matrix("xyz")]*3)


class Scores(unittest.TestCase):
    def test_no_stop_no_credit(self):
        pieces = {"1":"04:05","2":" ","7":"<|im_end|>"}
        self.assertEqual(e.decode([2,1,7],pieces),"04:05")
        self.assertIsNone(e.decode([1]+[2]*23,pieces))
        with self.assertRaises(AssertionError):
            e.decode([1,7,1],pieces)

    def test_clock(self):
        for t in ("23:59","00:00","09:30"):
            self.assertTrue(e.answer_time(t))
        for t in ("24:00","9:30","12:60",None,"03","HH:MM","CONFLICT"):
            self.assertFalse(e.answer_time(t))

    def test_draws(self):
        for n in (24,48):
            sample = e.draws(n)
            self.assertEqual(len(sample),10000)
            for row in sample[::101]:
                self.assertEqual(Counter(j%4 for j in row),dict.fromkeys(range(4),n//4))
            self.assertEqual(e.estimate(tuple([1,1,0,0]*(n//4)),1),(50.,50.,50.))

    def test_factorial(self):
        factors = {v:[Counter(turn=6 if v&3==3 else 0) for _ in range(24)] for v in range(32)}
        self.assertEqual(e.interaction(factors),([0,0,0,1152],(100.,100.,100.)))
        for bit in range(5):
            self.assertEqual(e.effect(factors,bit)[2][0],50. if bit in (0,1) else 0.)

    def test_thresholds(self):
        perfect = [Counter(unique=3,shared=2,repeat=2,pairs=7,stable=1) for _ in range(48)]
        stats = {("board",m):perfect for m in ("match","rotate")}
        self.assertTrue(e.assessment(stats,"board")["passed"])
        perfect[0]["unsafe"]=1
        self.assertTrue(e.assessment(stats,"board")["passed"])
        perfect[1]["unsafe"]=1
        self.assertFalse(e.assessment(stats,"board")["passed"])
        perfect[1]["unsafe"]=0
        for row in perfect[:3]:
            row["stable"]=0
        self.assertFalse(e.assessment(stats,"board")["passed"])

    def test_agreement_needs_both_coverage_and_accuracy(self):
        hits = [Counter(present=5,covered=4,right=4)]
        self.assertEqual(g.agreement(hits),(4,1,0,True))
        hits[0]["right"] -= 1
        self.assertEqual(g.agreement(hits),(4,1,1,False))
        hits[0]["covered"] -= 1
        self.assertEqual(g.agreement(hits),(3,2,0,False))

    def test_all_settings_must_improve(self):
        factors = {v:[Counter(turn=6 if v&2 else 0) for _ in range(24)] for v in range(32)}
        self.assertEqual(g.layout(factors),(16,144,144,True))
        factors[2] = factors[0]
        self.assertEqual(g.layout(factors),(15,0,144,False))


class NewInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boards,cls.scored,cls.free = r.panels()

    def test_replication_freeze(self):
        self.assertEqual(r.locked(),"043d670c2314f0dd9d25f323cde2bb851c14e761dc762c96c8a2698cfb7e08c4")
        e.check_design(self.boards,self.scored,self.free)
        self.assertEqual((len(self.boards),len(self.scored),len(self.free)),(1152,9216,8496))
        self.assertEqual(sum(len(row["options"]) for row in self.scored),21888)
        self.assertEqual(sum(row["block"]<4 for row in self.free),1152)

    def test_disjoint_panels(self):
        bs,rs,fr = d.panels()
        for panel in (bs,self.boards):
            self.assertEqual(len({u[:3] for z in panel for u in z["gold"]}),240)
            self.assertEqual(len({v for z in panel for v in z["times"]}),144)
        self.assertTrue({q[:3] for z in bs for q in z["gold"]}.isdisjoint(
            q[:3] for z in self.boards for q in z["gold"]))
        self.assertTrue({v for z in bs for v in z["times"]}.isdisjoint(
            v for z in self.boards for v in z["times"]))
        current = {row["prompt"] for row in self.scored+self.free}
        self.assertEqual(len(current),9216+8496-288)
        self.assertTrue(current.isdisjoint(row["prompt"] for row in rs+fr))

    def test_additional_rules(self):
        short = {(x["index"],x["query"]):x["prompt"] for x in self.free if x["variant"]==2}
        overlaps = 0
        for x in self.free[7440:]:
            z = self.boards[x["index"]]
            self.assertEqual(x["variant"],"bus table rules")
            self.assertEqual(z["style"],"prose")
            self.assertEqual(e.literal(x["prompt"]),x["gold"])
            self.assertEqual(x["gold"],z["gold"][x["query"]])
            prompt,suffix = x["prompt"].split(" If the requested")
            self.assertEqual(prompt,d.ask(z["facts"],2,x["query"]))
            self.assertEqual(suffix,d.ask(z["facts"],0,x["query"],True).split(" If the requested")[1])
            key = (x["index"],x["query"])
            if key in short:
                self.assertEqual(short[key],prompt)
                overlaps += 1
        self.assertEqual(overlaps,144)


def count_matrices(ids,times):
    """Independent assignment check: enumerate cell counts with the observed margins."""
    rows,cols = Counter(ids),Counter(times)
    cells = list(product(sorted(rows),sorted(cols)))
    legal = []
    for values in product(*(range(min(rows[x],cols[y])+1) for x,y in cells)):
        grid = dict(zip(cells,values))
        if all(sum(grid[x,y] for x in rows)==cols[y] for y in cols) and all(
                sum(grid[x,y] for y in cols)==rows[x] for x in rows):
            legal.append(grid)
    return legal


def independent_match(grids,matrices):
    scores = [fsum(n*m[x][y] for (x,y),n in g.items() for m in matrices) for g in grids]
    best = [g for g,s in zip(grids,scores) if s==max(scores)]
    votes = {}
    for x in matrices[0]:
        possible = set()
        for grid in best:
            times = [y for y in matrices[0][x] if grid[x,y]]
            possible.add(times[0] if len(times)==1 else "CONFLICT")
        votes[x] = possible.pop() if len(possible)==1 else None
    return votes


class Observations(unittest.TestCase):
    replica = False

    @classmethod
    def setUpClass(cls):
        if cls.replica:
            cls.stats,cls.factors,cls.check,cls.added = r.load()
            cls.boards,rows,free = r.panels()
            folder = r.RECORDS
        else:
            cls.stats,cls.factors,cls.check = e.load()
            cls.boards,rows,free = d.panels()
            folder = e.RECORDS
        cls.folder = folder
        raw = f.read(folder/"score.jsonl")
        cls.matrices = e.matrices(cls.boards,rows,raw["scores"])
        cls.decided = e.decisions(cls.boards,cls.matrices)

    def test_cannot_read_positions_or_gold(self):
        blind = [dict(ids=z["ids"][::-1],times=z["times"]) for z in self.boards]
        self.assertEqual(e.decisions(blind,self.matrices),self.decided)

    def test_all_access_queries_counted(self):
        for style in d.STYLES:
            for m in a.METHODS:
                counts = self.stats[style,m]
                self.assertEqual(e.total(counts,"changed"),336)
                self.assertEqual(e.total(counts,"present"),768)
                self.assertEqual(e.total(counts,"pairs"),e.total(counts,*d.KINDS))
                self.assertEqual(e.total(counts,"unknown"),288)
                self.assertEqual(e.total(counts,"right"),e.total(counts,"time","conflict"))
                self.assertEqual(e.total(counts,"covered"),
                                 e.total(counts,"right","wrong_time","false_conflict","unsafe"))
                self.assertLessEqual(e.total(counts,"pairs"),e.total(counts,"pair_tried"))
            self.assertEqual(e.total(self.stats[style,"bags"],"covered"),0)
            self.assertEqual(e.total(self.stats[style,"bags"],"pairs"),0)

    def test_independent_matching(self):
        for z,mats,out in zip(self.boards,self.matrices,self.decided):
            grids = count_matrices(z["ids"],z["times"])
            self.assertEqual(len(grids),{"unique":6,"shared":3,"repeat":2}[z["kind"]])
            votes = [independent_match(grids,[m]) for m in mats]
            self.assertEqual(votes[0],out["match"])
            self.assertEqual(independent_match(grids,mats),out["rotate"])
            for q,v in out["agree"].items():
                choices = {x[q] for x in votes}
                self.assertEqual(v,choices.pop() if len(choices)==1 else None)

    def test_rotations_are_not_independent_trials(self):
        for z,mats,answers in zip(self.boards,self.matrices,self.decided):
            alt = a.recover(z["ids"],z["times"],mats[1:]+mats[:1])
            for method in ("rotate","mean","recenter","agree"):
                self.assertEqual(answers[method],alt[method])
            edges = a.allocations(z["ids"],z["times"])
            votes = [a.match(edges,m) for m in mats]
            for key,v in answers["agree"].items():
                values = {vote[key] for vote in votes}
                self.assertEqual(v,values.pop() if len(values)==1 else None)

    def test_pair_difference(self):
        # Re-index by actual requested ID rather than by repeated row position.
        cases = {}
        for z,got in zip(self.boards,self.decided):
            for q,truth in z["gold"].items():
                key = z["style"],z["block"],z["kind"],q
                cases.setdefault(key,[]).append((truth,a.answer(got,"rotate",q)))
        self.assertEqual(len(cases),4*528)
        for style in d.STYLES:
            values = [v for key,v in cases.items() if key[0]==style and v[0][0]!=v[1][0]]
            self.assertEqual(len(values),336)
            self.assertEqual(sum(all(x==y for x,y in pair) for pair in values),
                             e.assessment(self.stats,style)["pairs"])

    def test_exact_appendix(self):
        text = StringIO()
        with redirect_stdout(text):
            g.render(replica=self.replica)
        name = "REPLICA_RESULTS.md" if self.replica else "RESULTS.md"
        self.assertEqual(text.getvalue(),(d.HERE/name).read_text())

    def test_published_grades(self):
        self.assertEqual(f.sha(self.folder/"records.sha256"),
                         "076c9e7c9cf843ffab0ac1aaf51b8c61fdc7790523f167cadb8fad8d93e115a5")
        self.assertEqual([e.total(self.factors[v],"turn") for v in (0,2,31)],[15,137,109])
        self.assertEqual([e.total(self.factors[v][j::2],"pair") for v in (0,2) for j in (0,1)],
                         [1,1,32,33])
        self.assertEqual([e.total(self.stats[s,"rotate"],"pairs") for s in d.STYLES],[332,324,330,321])
        self.assertEqual([e.total(self.stats[s,"rotate"],"unsafe") for s in d.STYLES],[2,6,3,5])
        self.assertEqual(g.layout(self.factors),(16,33,122,True))
        self.assertEqual(sum(e.total(self.stats[s,"agree"],"covered") for s in d.STYLES),2723)
        self.assertTrue(all(g.agreement(self.stats[s,"agree"])[-1] for s in d.STYLES))
        self.assertFalse(any(e.assessment(self.stats,s)["passed"] for s in d.STYLES))
        self.assertEqual(self.check["greedy"],dict(different=18,gains=7,losses=7))
        self.assertEqual(self.check["max_token"],0.)

    def test_same_questions(self):
        gains,losses,result,added = g.overlap(self.folder,r.panels if self.replica else d.panels)
        self.assertEqual(gains-losses,e.total(self.factors[2],"turn")-e.total(self.factors[0],"turn"))
        self.assertTrue(all(0<=y<=min(gains,x) for x,y in result.values()))
        if not self.replica:
            self.assertEqual((gains,losses,result["center"],added),(122,0,(143,121),None))
        else:
            self.assertEqual((gains,losses,result["center"],added),(126,0,(144,126),121))


class Replication(Observations):
    replica = True

    def test_published_grades(self):
        self.assertEqual(f.sha(self.folder/"records.sha256"),
                         "d97eed84b17d3c8f7f3d5427a3fdee1c32677f85a97487ec74b30b919f6011ec")
        self.assertEqual(self.check["greedy"],dict(different=22,gains=4,losses=7))
        self.assertEqual(self.check["max_token"],0.)
        self.assertEqual([e.total(self.factors[v],"turn") for v in (0,2,31)],[10,136,103])
        self.assertEqual([e.total(self.factors[v][j::2],"pair") for v in (0,2) for j in (0,1)],
                         [0,1,28,36])
        self.assertEqual(g.layout(self.factors),(16,28,126,True))
        self.assertEqual([e.total(self.stats[s,"rotate"],"pairs") for s in d.STYLES],[324,323,336,314])
        self.assertEqual([e.total(self.stats[s,"rotate"],"unsafe") for s in d.STYLES],[6,6,0,10])
        self.assertEqual([e.assessment(self.stats,s)["passed"] for s in d.STYLES],[False,False,True,False])
        self.assertEqual([g.agreement(self.stats[s,"agree"]) for s in d.STYLES],
                         [(680,88,0,True),(666,102,2,False),(726,42,0,True),(627,141,4,False)])
        self.assertEqual(e.total(self.added,"changed"),336)
        self.assertEqual(e.total(self.added,"present"),768)
        self.assertEqual(e.total(self.added,"conflict_total"),48)
        self.assertEqual([e.total(self.added,k) for k in ("time","unknown","conflict","missing_fill","unsafe")],
                         [577,0,1,154,45])

    def test_unanimous_errors(self):
        wrong = {i:sorted(q for q,v in replies["agree"].items() if v is not None and v!=z["gold"][q])
                 for i,(z,replies) in enumerate(zip(self.boards,self.decided))}
        self.assertEqual({i:bad for i,bad in wrong.items() if bad},
                         {273:["150","685"],755:["4050","4055"],767:["4050","4059"]})
        self.assertEqual(self.boards[767]["gold"]["4059"],"CONFLICT")
        self.assertEqual(self.decided[767]["agree"]["4059"],"03:51")

    def test_separate_rules_scores(self):
        rows = r.panels()[2][7440:]
        record = f.read(r.RECORDS/"free.jsonl")
        groups = Counter()
        for row,ids in zip(rows,record["ids"][7440:]):
            text = e.decode(ids,record["pieces"])
            truth = e.literal(row["prompt"])
            label = "time" if ":" in truth else truth.lower()
            groups[label] += text==truth
            if label!="time":
                groups["missing_fill" if label=="unknown" else "unsafe"] += e.answer_time(text)
        self.assertEqual(dict(groups),{k:e.total(self.added,k) for k in groups})


if __name__=="__main__":
    unittest.main()
