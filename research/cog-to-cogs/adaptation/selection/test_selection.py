"""Check disjointness, the three-way decision, whole-board matching and inference."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from math import exp, fsum
from pathlib import Path
import re
from statistics import median
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recount as a
from recount import b, f
import controls
import selection_tables as g


def read_answer(key, text):
    """Literal grammar control. No row metadata, candidates or model scores."""
    if key in ("rewrite", "reorder"):
        bus = re.search(r"route (\d+) depart", text).group(1)
        return re.search(r"(\d\d:\d\d) \| Route "+bus, text).group(1)
    if key == "gate":
        bus = re.search(r"For route (\d+)", text).group(1)
        return (re.search("Route "+bus+r" uses gate (\d+)", text) or
                re.search(r"Gate (\d+) serves route "+bus, text)).group(1)
    return controls.solve(text)


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = b.panels()

    def test_freeze(self):
        self.assertEqual(b.locked(), "351a907f207277a3e3a4858fa875fdb106446959eddba05ce8f06221f41a1cf1")
        self.assertEqual([len(self.data[k]) for k in ("train",*b.CORE)], [192,288,288,144])
        self.assertEqual([len(self.data[k]) for k in b.MONITORS], [48]*6)

    def test_disjoint(self):
        train, test = self.data["train"], self.data["rewrite"]
        for field in ("gold", "query"):
            first, second = ({r[field] for r in rows} for rows in (train,test))
            self.assertEqual((len(first),len(second)), (96,144))
            self.assertTrue(first.isdisjoint(second))
        previous = {r["key"] for s in f.panels().values() for rs in s.values() for r in rs}
        previous |= {int(v) for rs in b.c.design().values() for r in rs
                     for v in re.findall(r"\b\d{3}\b",r["prompt"])}
        now = {int(v) for rs in self.data.values() for r in rs for v in re.findall(r"\b\d{3}\b",r["prompt"])}
        self.assertEqual(len(now), 380)
        self.assertTrue(previous.isdisjoint(now))

    def test_literal_control(self):
        for key, rows in self.data.items():
            for row in rows:
                gold = read_answer(key, row["prompt"])
                self.assertEqual(gold, row["gold"])
                self.assertTrue(f.grade(row, gold, True)["hit"])
                self.assertFalse(f.grade(row, gold, False)["hit"])

    def test_strata_and_ownership(self):
        for key in ("train","familiar","rewrite"):
            rows = self.data[key]
            self.assertEqual(Counter((r["same"],r["rounded"]) for r in rows),
                             {(h,m):len(rows)//4 for h in (False,True) for m in (False,True)})
            for i in range(0,len(rows),6):
                first, second = rows[i:i+3], rows[i+3:i+6]
                self.assertIn(tuple(b.targets(first)), b.PERMS)
                self.assertIn(tuple(b.targets(second)), b.PERMS)
                self.assertEqual(len({r["query"] for r in first}), 3)
                for x,y in zip(first,second):
                    self.assertEqual(x["query"],y["query"])
                    self.assertEqual(x["candidates"],y["candidates"])
                    self.assertNotEqual(x["gold"],y["gold"])
                    self.assertEqual(re.sub(r"\b\d{3}\b","",x["prompt"]),
                                     re.sub(r"\b\d{3}\b","",y["prompt"]))
                    clocks = x["candidates"]
                    self.assertEqual(clocks, re.findall(r"\b\d\d:\d\d\b", x["prompt"]))
                    self.assertEqual(len({v[:2] for v in clocks}), 1 if x["same"] else 3)
                    self.assertEqual(len({v[3:] for v in clocks}), 3)
                    self.assertEqual(sum(v.endswith((":00",":30")) for v in clocks), int(x["rounded"]))

    def test_rewrite_and_order(self):
        for x,y in zip(self.data["familiar"],self.data["rewrite"]):
            self.assertNotEqual(x["prompt"],y["prompt"])
            for key in ("gold","query","block","version","candidates"):
                self.assertEqual(x[key],y[key])
        for i,r in enumerate(self.data["reorder"]):
            x = self.data["rewrite"][(i//3)*6+i%3]
            self.assertEqual(x["query"], r["query"])
            self.assertEqual(x["gold"], r["gold"])
            self.assertNotEqual(x["candidates"],r["candidates"])
            self.assertEqual(sorted(x["prompt"].splitlines()), sorted(r["prompt"].splitlines()))

    def test_supervision(self):
        train = self.data["train"]
        seen = []
        for seed in b.SEEDS:
            plan = b.plan(seed, train)
            self.assertEqual(sorted(step["block"] for step in plan), list(range(32)))
            for step in plan:
                for label in ("target","shuffle"):
                    self.assertIn(tuple(step[label][:3]), b.PERMS)
                    self.assertIn(tuple(step[label][3:]), b.PERMS)
            seen.append(sum(x==y for s in plan for x,y in zip(s["target"],s["shuffle"])))
        self.assertEqual(seen,[47,55,73,66,70])

    def test_shortcuts(self):
        for k in ("familiar","rewrite"):
            gold = b.targets(self.data[k])
            for positions in ([[j]*288 for j in range(3)] + [list(p)*96 for p in b.PERMS]):
                mock = {k:dict(rank=[x==y for x,y in zip(gold,positions)])}
                self.assertEqual(sum(a.counts(mock,"rank",k)[0]),0)
            self.assertEqual(sum(j==i%3 for i,j in enumerate(gold)),103)

    def test_round_counts(self):
        for key,expected in (("train",(16,16)), ("familiar",(26,22)), ("rewrite",(26,22)),
                             ("reorder",(13,11))):
            actual = Counter(r["gold"][-2:] for r in self.data[key])
            self.assertEqual((actual["00"],actual["30"]),expected)

    def test_fallback_is_a_separate_test(self):
        for known,missing,conflict in zip(*(self.data[k] for k in ("full","missing","conflict"))):
            self.assertEqual(missing["gold"],"UNKNOWN")
            self.assertEqual(conflict["gold"],"CONFLICT")
            for row in (missing,conflict):
                self.assertEqual(row["prompt"].split("When")[1],known["prompt"].split("When")[1])
                self.assertEqual(row["candidates"],known["candidates"])
                self.assertTrue(f.grade(row,known["gold"],True)["guess"])
                self.assertFalse(f.grade(row,"09:30",False)["guess"])
                self.assertFalse(f.grade(row,"09:73",True)["guess"])


class Decisions(unittest.TestCase):
    def test_unique_best(self):
        self.assertEqual(a.winner([-5.,-4.,-3.]),2)
        self.assertIsNone(a.winner([-2.,-3.,-2.]))
        self.assertEqual(a.assignment([[1.,2.,3.]]*3), (None,)*3)

    def test_match_ignores_row_and_column_bias(self):
        scores = [[-3,-5,-10],[-3,-2,-10],[-6,-9,-1]]
        gold = (0,1,2)
        self.assertEqual(a.assignment(scores), gold)
        changed = [[v-i-100*j for j,v in enumerate(row)] for i,row in enumerate(scores)]
        self.assertEqual([a.winner(row) for row in changed], [0]*3)
        self.assertEqual(a.assignment(changed), gold)

    def test_permutations(self):
        for perm in b.PERMS:
            matrix = [[10*int(i==j) for i in range(3)] for j in perm]
            self.assertEqual(a.assignment(matrix), perm)
            self.assertEqual(a.assignment(matrix[::-1]), perm[::-1])

    def test_assignment_does_not_use_gold_or_other_displays(self):
        rows = b.panels()["rewrite"][:6]
        values = [[[-1 if v==r["gold"] else -7]*4 for v in r["candidates"]] for r in rows]
        original = a.rank(rows,values)
        changed = [dict(row,gold=row["candidates"][(j+1)%3]) for row,j in zip(rows,b.targets(rows))]
        blinded = a.rank(changed,values)
        self.assertFalse(any(blinded["rank"]) or any(blinded["joint"]))
        altered = a.rank(rows,values[:3]+values[3:][::-1])
        for key in ("choice","matching"):
            self.assertEqual(original[key],blinded[key])
            self.assertEqual(original[key][:3],altered[key][:3])
            self.assertNotEqual(original[key][3:],altered[key][3:])

    def test_reject_invalid_scores(self):
        rows = b.panels()["rewrite"][:3]
        for invalid in (float("nan"),float("inf"),-float("inf"),.1):
            with self.assertRaises(AssertionError):
                a.rank(rows,[[[-1,-2,-3,invalid]]*3]*3)
        with self.assertRaises(AssertionError):
            a.rank(rows,[[[-1,-2,-3]]*3]*3)

    def test_four_tokens_score_through_eos(self):
        rows = b.panels()["rewrite"][:3]
        values = [[[-1,-2,-3,0 if v==r["gold"] else -7] for v in r["candidates"]] for r in rows]
        ranked = a.rank(rows, values)
        self.assertTrue(all(ranked["rank"]) and all(ranked["joint"]))
        for opts in values:
            for s in opts:
                s[3] = 0
        tied = a.rank(rows, values)
        self.assertFalse(any(tied["rank"]) or any(tied["joint"]))

    def test_pair_is_same_bus(self):
        run = {"rewrite":dict(rank=[True,False,True,True,True,False]),"reorder":dict(rank=[False,True,True])}
        for metric,count,size in (("turn",4,6),("pair",1,3),("query",2,6),("display",0,2),("all",0,1)):
            self.assertEqual(a.counts(run,"rank","rewrite",metric),([count],size))
        self.assertEqual(a.counts(run,"rank","reorder"),([1],3))
        self.assertEqual(a.changes([True,False],[False,True]),(1,1))

    def test_bootstrap(self):
        samples = a.draws()
        self.assertEqual(len(samples),10000)
        for seeds,idx in samples[::101]:
            self.assertEqual(len(seeds),5)
            self.assertEqual(Counter(i%4 for i in idx),dict.fromkeys(range(4),12))
        series = [[0,0,1,2]*12 for _ in range(5)]
        self.assertEqual(a.interval(series,3),[25.,25.])
        self.assertEqual(a.delta(series,3),25.)

    def test_thresholds(self):
        runs = {}
        for policy in b.POLICIES:
            for seed in b.SEEDS:
                bits = [policy == "select"]*288
                result = {k:dict(rank=bits,greedy=bits) for k in ("rewrite","familiar")}
                result["reorder"] = dict(rank=bits[:144])
                for k in b.MONITORS:
                    result[k] = dict(greedy=[True]*48, replies=[dict(hit=True,guess=False)]*48)
                runs[policy,seed] = result
        self.assertTrue(a.assess(runs)["usable"])
        for seed in b.SEEDS:
            runs["select",seed]["gate"]["greedy"][0] = False
        self.assertTrue(a.assess(runs)["selection"])
        self.assertFalse(a.assess(runs)["usable"])
        for seed in b.SEEDS:
            runs["reference",seed]["rewrite"] = runs["select",seed]["rewrite"]
        self.assertFalse(a.assess(runs)["selection"])


class Frozen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = b.panels()
        record = f.read(a.RECORDS/"baseline.jsonl")
        a.check_options(cls.data,record["labels"],record["pieces"])
        cls.original = record["runs"][0]
        cls.base = a.decode(cls.data,cls.original,record["pieces"])

    def test_independent_output_head(self):
        scores = f.read(a.RECORDS/"audit.jsonl")["scores"]
        self.assertEqual(sum(len(options) for rows in scores.values() for options in rows),2736)
        self.assertEqual(scores,self.original["scores"])

    def test_initial_objectives(self):
        audit = a.unpadded(a.RECORDS,self.data)
        distinct = set()
        for seed in b.SEEDS:
            record = f.read(a.RECORDS/f"fit-{seed}.jsonl")
            distinct.add(record["vectors"])
            a.check_training(record,self.data["train"])
            self.assertLess(a.check_first_step(record,audit),3e-6)
            record["steps"][0]["objective"][2][0] -= .001
            with self.assertRaises(AssertionError):
                a.check_first_step(record,audit)
        self.assertEqual(len(distinct),5)

    def test_unedited_generation(self):
        hits = {k:sum(self.base[k]["greedy"]) for k in (*b.CORE,*b.MONITORS)}
        self.assertEqual(hits,dict(familiar=18,rewrite=205,reorder=102,full=0,missing=0,
                                   conflict=45,intent=28,gate=39,compare=26))
        self.assertEqual(a.changes(self.base["familiar"]["greedy"],self.base["rewrite"]["greedy"]),(190,3))
        for k,stubs,absent,minute00 in (("familiar",185,79,54),("rewrite",42,21,11)):
            xs = self.base[k]["replies"]
            self.assertTrue(all(x["ended"] for x in xs))
            self.assertEqual(sum(bool(re.fullmatch(r"\d\d",x["text"])) for x in xs),stubs)
            other = [x["text"] for r,x in zip(self.data[k],xs)
                     if x["valid"] and ":" in x["text"] and x["text"] not in r["candidates"]]
            self.assertEqual((len(other),sum(v.endswith(":00") for v in other)),(absent,minute00))

    def test_scoring_methods(self):
        for key,turns,pairs in (("familiar",[220,288,18],[83,144,2]),
                                ("rewrite",[258,282,205],[117,138,71]),
                                ("reorder",[122,135,102],[114,131,75])):
            self.assertEqual([g.total(self.base,m,key,"turn") for m in a.METHODS],turns)
            self.assertEqual([g.total(self.base,m,key) for m in a.METHODS],pairs)
        self.assertEqual([g.total(self.base,m,"rewrite","pair",1) for m in a.METHODS],[68,72,38])
        self.assertEqual(a.changes(self.base["rewrite"]["rank"],self.base["rewrite"]["joint"]),(26,2))
        self.assertEqual(g.total(self.base,"joint","train","display"),63)

    def test_boards_with_same_hour(self):
        prose,board = self.base["familiar"],self.base["rewrite"]
        for i,clock in ((78,"11:37"),(81,"11:49")):
            self.assertEqual(self.data["rewrite"][i]["query"],300)
            self.assertEqual(self.data["rewrite"][i]["gold"],clock)
            self.assertEqual(prose["replies"][i]["text"],"23")
            self.assertEqual(board["replies"][i]["text"],clock)
        self.assertEqual(prose["choice"][42:45],[1,1,1])
        self.assertEqual(prose["matching"][42:45],[2,1,0])
        self.assertEqual(prose["joint"][42:45],[True]*3)
        self.assertEqual(board["joint"][72:75],[False,True,False])

    def test_listed_probability(self):
        for k,expected in (("familiar",.009865252501), ("rewrite",.843871795244)):
            scores = self.base[k]["scores"]
            mass = [fsum(map(exp,row)) for row in scores]
            self.assertAlmostEqual(median(mass),expected,places=10)
            self.assertTrue(all(0 < v <= 1 for v in mass))

    def test_joint_ignores_order(self):
        for key in ("train",*b.CORE):
            block = self.base[key]
            for i in range(0,len(block["scores"]),3):
                matrix = block["scores"][i:i+3]
                for perm in b.PERMS:
                    new = a.assignment([[row[j] for j in perm] for row in matrix])
                    self.assertEqual([perm[j] for j in new],block["matching"][i:i+3])


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels, cls.runs = a.load()

    def test_record_counts(self):
        self.assertEqual(f.sha(a.RECORDS/"records.sha256"),
                         "87ab3fbdef64eabc9272c0e4021ac708b0d33b9d547939b0c285599161259ac3")
        self.assertEqual(len(a.ledger(a.RECORDS).splitlines()),17)
        self.assertEqual(set(self.runs),{(arm,s) for arm in b.POLICIES for s in b.SEEDS})
        for run in self.runs.values():
            self.assertEqual(sum(len(block.get("replies",[])) for block in run.values()),1008)
            self.assertEqual(sum(len(opts) for block in run.values() for opts in block.get("scores",[])),2736)

    def test_replay_evidence(self):
        for seed in b.SEEDS:
            fit = f.read(a.RECORDS/f"fit-{seed}.jsonl")
            replay = f.read(a.RECORDS/f"replay-{seed}.jsonl")
            del fit["seconds"]
            self.assertEqual(replay["replay"],f.digest(fit))
            self.assertEqual(len(fit["steps"]),32)
            self.assertTrue(all(abs(x-.6)<1e-5 for x in fit["norms"]))
            fit["steps"][-1]["gradient"] = "0"*64
            self.assertNotEqual(replay["replay"],f.digest(fit))

    def test_changed_pairs_by_query_id(self):
        # Index directly by bus rather than relying on row offsets.
        for key in ("train","familiar","rewrite"):
            rows = self.panels[key]
            for run in self.runs.values():
                for method in a.METHODS:
                    if method not in run[key]:
                        continue
                    yes = Counter(r["query"] for r,x in zip(rows,run[key][method]) if x)
                    self.assertEqual(g.total(run,method,key),sum(n==2 for n in yes.values()))

    def test_primary(self):
        q = a.assess(self.runs)
        self.assertFalse(q["selection"] or q["usable"])
        self.assertEqual(q["diff"],400/144)
        self.assertEqual(q["ci"],[-2400/144,1400/144])
        self.assertEqual(q["familiar"],3800/144)
        self.assertEqual(q["turn"],2400/288)
        self.assertEqual(q["pairs"],1900/144)
        self.assertEqual(q["controls"],dict(reference=2700/144,shuffled=1700/144))
        for k,expected in (("familiar",[123,111,121,125,120]), ("rewrite",[100,121,123,99,130])):
            counts = [g.total(self.runs["select",s],"rank",k) for s in b.SEEDS]
            self.assertEqual(counts,expected)
        protected = a.assess(self.runs,"protected")
        self.assertFalse(protected["selection"] or protected["usable"])
        self.assertEqual(protected["diff"],100/144)
        self.assertEqual(protected["separate"][1],0)

    def test_gain_is_not_all_new_selection(self):
        for k,expected in (("familiar",(783,2,652)),("rewrite",(178,50,142))):
            old = self.runs["frozen",307][k]
            new = [self.runs["select",s][k] for s in b.SEEDS]
            changed = [a.changes(old["greedy"],v["greedy"]) for v in new]
            prior = sum(y and not x and r for v in new
                        for x,y,r in zip(old["greedy"],v["greedy"],old["rank"]))
            self.assertEqual((*map(sum,zip(*changed)),prior),expected)

    def test_interference(self):
        def stats(arm,key):
            return [sum(x[key] for k in ("missing","conflict") for x in self.runs[arm,s][k]["replies"])
                    for s in b.SEEDS]
        self.assertEqual(stats("frozen","guess"),[3]*5)
        self.assertEqual(stats("select","guess"),[40,5,21,41,75])
        self.assertEqual(stats("select","hit"),[7,43,24,6,0])
        self.assertEqual(stats("protected","guess"),[11,12,7,7,9])
        effects = a.side_effects(self.runs,"select")
        self.assertEqual([effects[k] for k in ("intent","gate","compare")],[25.,12.5,100/48])

    def test_failed_control_retained(self):
        failed = self.runs["shuffled",317]
        rows = [x for k in (*b.CORE,*b.MONITORS) for x in failed[k]["replies"]]
        self.assertEqual((len(rows),sum(x["hit"] for x in rows),sum(not x["ended"] for x in rows)),
                         (1008,0,905))
        self.assertEqual(g.total(failed,"rank","rewrite"),0)

    def test_exact_tables(self):
        output = StringIO()
        with redirect_stdout(output):
            g.render()
        self.assertEqual(output.getvalue(),(b.HERE/"RESULTS.md").read_text())


if __name__ == "__main__":
    unittest.main()
