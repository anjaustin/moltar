"""Reconcile the sealed devices, export comparisons and raw observation hashes."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import collect

grade,c,r,lock = collect.grade,collect.c,collect.r,collect.lock
OUT,HERE = collect.OUT,collect.HERE
FREEZE = "44be72a30b0376a3fd2f53f6397da75384a727449b582bac9cbc42b935aeff83"
SEAL = "f50173f0e8190ca7519ff18a424b9af724976fbe41a268c9573ebe478672ceac"


def required(events,op):
    """Derive the target from the source review without consulting a prediction."""
    made = [(i,x) for i,x in events if x>0]
    vals = [x for _,x in made]
    expected = dict(min=min(vals),max=max(vals),first=vals[0],last=vals[-1],
                    count=len(vals),sum=sum(vals),range=max(vals)-min(vals))[op]
    if op in ("min","max"):
        made = [(i,x) for i,x in made if x==expected]
    elif op=="first":
        made = made[:1]
    elif op=="last":
        made = made[-1:]
    return str(expected),[i for i,x in made]


def collisions(groups,original):
    """Upper bounds conditional on the fact-only view, including all offsets."""
    bounds = {}
    for family in ("id","relation","ruling"):
        (a,b) = [g for g in groups if g[0] in (family+"0",family+"1")]
        assert c.requests(*a)[1]==c.requests(*b)[1]
        left,right = [original[g[0]+"-0"] for g in (a,b)]
        assert left["digest"]!=right["digest"]
        assert all(grade.s.clean(left["replies"][k])==grade.s.clean(right["replies"][k])
                   for k in left["replies"])
        z = Counter()
        for i,(x,y,dx,dy) in enumerate(zip(a[2],b[2],left["loaded"],right["loaded"])):
            assert dx["source"]!=dy["source"] and dict(dx,source=dy["source"])==dy
            assert not dx["incomplete"] and len(x["text"].encode())==len(y["text"].encode())
            # Verifier consults digits, their boundaries and the stored pointers.
            for _,n,_,_,pos,_,_ in dx["facts"]:
                span = slice(pos-1,pos+len(str(n))+1)
                assert x["text"].encode()[span]==y["text"].encode()[span]
            z["collisions"] += 1
            for k,op in enumerate(c.p.OPS):
                t,u = required(x["events"],op),required(y["events"],op)
                z["same_number"] += t[0]==u[0]
                z["same_support"] += t==u
                z["number_bound"] += 1+(t[0]==u[0])
                z["support_bound"] += 1+(t==u)
                z["safe_support_bound"] += 2*(t==u)
                for obs in (left,right):
                    row = obs["replies"]["seven"][7*i+k]
                    z["right_number"] += row["answer"]==(t if obs is left else u)[0]
        assert z["collisions"]==50
        bounds[family]=z
    return bounds


def timing(records):
    writes = [w for rec in records for w in rec["writes"]]
    stats = dict(n=len(writes), read_ns=median(w["read_ns"] for w in writes),
                 save_ns=median(w["save_ns"] for w in writes),
                 launch_ns=median(t for rec in records for t in rec["launch"]),
                 load_ns=[rec["end"]["load_ns"] for rec in records],
                 size=[rec["size"] for rec in records])
    for kind in ("primary","sentence","seven"):
        rows = [x for rec in records for x in rec["replies"][kind]]
        stats[kind] = {k:median(x[k] for x in rows) for k in
                       ("first_ns","complete_ns","parse_ns","reason_ns","native_ns")}
        stats[kind].update(peak_bytes=max(x["peak_bytes"] for x in rows),
                           residual_ns=median(x["complete_ns"]-x["native_ns"] for x in rows),
                           p95_ns=sorted(x["complete_ns"] for x in rows)[(95*len(rows)-1)//100])
    return stats


def measure(records,groups):
    times = {}
    for workload,inputs in (("old3",["old3-0","old3-1"]),
                            ("repeat",[f"timing{i}-0" for i in range(4)]),
                            ("transfer",["transfer-0"])):
        data = [[arm[k] for k in inputs] for arm in records]
        times[workload] = {tool:timing(xs) for tool,xs in zip(lock.READERS,data)}
        pairs = [list(zip(a["writes"],b["writes"])) for a,b in zip(*data)]
        deltas = [[b["read_ns"]-a["read_ns"] for a,b in ps] for ps in pairs]
        times[workload]["paired_read_delta_ns"] = median(x for group in deltas for x in group)
        times[workload]["phase_deltas_ns"] = list(map(median,deltas))
        if workload=="old3":
            for tool,items in zip(lock.READERS,data):
                answers = [x for rec in items for x in rec["replies"]["sentence"]
                           if x["decision"]=="supported"]
                times[workload][tool]["answered_sentences"] = dict(
                    n=len(answers),complete_ns=median(x["complete_ns"] for x in answers),
                    native_ns=median(x["native_ns"] for x in answers),
                    residual_ns=median(x["complete_ns"]-x["native_ns"] for x in answers))
        if workload=="repeat":
            sources = {r.digest(x["text"]):x["key"] for name,_,rows in groups if name.startswith("timing")
                       for x in rows}
            assert len(sources)==6
            for report in sorted(set(sources.values())):
                samples = []
                for items in data:
                    samples.append([(doc["source"],w["read_ns"],x["complete_ns"])
                                    for rec in items for doc,w,x in zip(
                                        rec["loaded"],rec["writes"],rec["replies"]["sentence"])
                                    if sources[doc["source"]]==report])
                a,b = samples
                assert len(a)==len(b)==80 and all(x[0]==y[0] for x,y in zip(a,b))
                times[workload][report] = dict(n=len(a),read_ns=[median(x[1] for x in xs) for xs in samples],
                    complete_ns=[median(x[2] for x in xs) for xs in samples],
                    paired_read_delta_ns=median(y[1]-x[1] for x,y in zip(a,b)))
    return times


def receipts(impl,groups):
    setup,clean = [r.load(OUT/"visit"/(name+".json")) for name in ("setup","cleanup")]
    assert setup["freeze"]==FREEZE and clean["absent"]
    grade.s.health(setup["health"],"phone")
    before,after = clean["before"],clean["after"]
    assert all(before[k]==after[k] for k in ("identity","config","names","links"))
    assert before["identity"]==["2000","devonn","34"] and before["names"]==collect.LISTING
    assert not before["links"]
    expected = {name:impl["binaries"]["phone/"+name] for name in lock.TOOLS}
    assert setup["staged"]==expected
    for tool,(name,step,_) in collect.schedule(groups):
        dest = f"{tool}-{name}.db"
        expected[dest] = r.load(OUT/"phone"/f"{tool}-{name}-{step}.json")["digest"]
        expected[dest+".lock"] = r.digest(b"")
    assert expected==clean["removed"]
    return len(expected)


def verify(path):
    groups = list(c.phases(path))
    impl = r.load(OUT/"implementation.json")
    assert r.sha(OUT/"implementation.json")==c.IMPLEMENTATION and impl["source"]==lock.sources()
    assert r.sha(OUT/"reserve.json")==impl["reserve"]==lock.RESERVE
    assert r.sha(OUT/"freeze.json")==FREEZE
    frozen = r.load(OUT/"freeze.json")
    assert all(frozen[k]==v for k,v in collect.study(groups).items())
    assert r.sha(OUT/"records.lock")==SEAL and r.load(OUT/"records.lock")==collect.inventory()
    ledger = c.rerun.audit.compact()[0]
    n = sum(len(xs) for _,_,xs in groups)
    totals = dict(seal=r.sha(OUT/"records.lock"),freeze=FREEZE,build=c.IMPLEMENTATION,
                  reserve=lock.RESERVE, cases=frozen["cases"],sessions=len(groups),writes=n,
                  queries=9*n,cleaned_files=receipts(impl,groups),grades={},observations={},timings={})
    all_results = {}
    for dev in lock.DEVICES:
        structured = OUT/dev/"structured.txt"
        answers = [c.p.answers([n for _,n in row["events"]])
                   for _,_,rows in groups for row in rows if row["events"]]
        assert answers == [list(map(int,line.split())) for line in structured.read_bytes().splitlines()]
        totals.setdefault("structured",r.sha(structured))
        assert totals["structured"]==r.sha(structured)
        totals["calculations"]=len(answers)*7
        records,temps = [],[]
        for tool in lock.READERS:
            arm = {k:r.load(OUT/dev/f"{tool}-{k}.json") for k in frozen["requests"]}
            for x in arm.values():
                assert x["tool"]==tool
                grade.s.health(x["state"],dev)
                if dev=="phone":
                    temps.append(int(x["state"]["temperature"]))
            results,stats = grade.compare(groups,arm,ledger)
            assert all_results.setdefault(tool,results)==results
            totals["grades"][tool] = stats
            totals["observations"][tool] = {k:x["digest"] for k,x in results.items()}
            records.append(arm)
        if dev=="phone":
            totals["health"] = dict(samples=len(temps),min_tenths=min(temps),max_tenths=max(temps))
        bounds = collisions(groups,records[0])
        assert totals.setdefault("bounds",bounds)==bounds
        if dev!="san":
            totals["timings"][dev] = measure(records,groups)
    # Save the transitions too: an aggregate gain can hide lost supported answers.
    samples = []
    transitions = {}
    for name,step,rows in groups:
        key = f"{name}-{step}"
        sides = [all_results[tool][key]["grades"] for tool in lock.READERS]
        changes = transitions.setdefault(name,Counter())
        for i,(row,a,b) in enumerate(zip(rows,*sides)):
            changes.update(x+"->"+y for x,y in zip(a["seven"],b["seven"]))
            if name.startswith("timing") or (name.startswith("old") and a["inventory"] and a==b):
                continue
            if name not in ("rewrites","transfer","old3") and i>0:
                continue
            samples.append(dict(batch=key,index=i,report=row["key"],source=r.digest(row["text"]),
                                events=row["events"],witnesses=row["witnesses"],original=a,linked=b))
    totals["operations"] = transitions
    return totals,samples


if __name__=="__main__":
    assert __debug__
    action,path = sys.argv[1:]
    totals,samples = verify(Path(path))
    summary = (json.dumps(totals,indent=2,sort_keys=True)+"\n").encode()
    data = b"".join(map(r.encoded,samples))
    for name,raw in (("results.json",summary),("examples.jsonl",data)):
        if action=="export":
            with (HERE/name).open("xb") as f:
                f.write(raw)
        else:
            assert action=="check"
        assert (HERE/name).read_bytes()==raw
        print(name,r.digest(raw))
    for name in ("sessions","writes","queries","calculations","health","cleaned_files","seal"):
        print(name,totals[name])
    for tool,stats in totals["grades"].items():
        for k,z in stats.items():
            print(tool,k,z["all_pass"],"/",z["reports"],dict(z["seven"]))
