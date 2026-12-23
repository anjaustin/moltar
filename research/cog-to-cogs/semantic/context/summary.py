"""Post-collection reconciliation, measurements and compact examples."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as v
import measure as m

r,w,OUT,HERE=m.r,m.w,m.OUT,m.HERE
FREEZE="0d40832b84d17a848b94d8a1b4215a4128cf7611fdc78e61919d2baca6d7a522"
SEAL="2551c3ff93955943cc6112db93a0781ea1bb6151f004cc249df32287e7440645"


def receipt(groups,frozen):
    start,clean=[r.load(OUT/"visit"/(name+".json")) for name in ("setup","cleanup")]
    assert start["freeze"]==FREEZE and clean["absent"]
    assert start["staged"]=={"context":frozen["binaries"]["phone"]}
    before,after=clean["before"],clean["after"]
    assert before["identity"]==["2000","devonn","34"] and before["names"]==m.LISTING
    assert not before["links"]
    assert all(before[k]==after[k] for k in ("links","names","identity","config"))
    removed=dict(start["staged"])
    states=[]
    for g in groups:
        x=r.load(OUT/"phone"/(w.label(g)+".json"))
        states.append(x["state"])
        db=g["name"]+".db"
        removed[db]=x["digest"]
        removed[db+".lock"]=r.digest(b"")
    assert clean["removed"]==removed
    for x in [start["health"],*states]:
        assert x["Thermal Status"]=="0" and x["BatteryLevelLow"]=="false"
    temps=[int(x["temperature"]) for x in states]
    return dict(samples=len(states),min_tenths=min(temps),max_tenths=max(temps),removed=len(removed))


def stats(rows,keys):
    return dict(n=len(rows),peak_bytes=max(x["peak_bytes"] for x in rows),
                **{k:median(x[k] for x in rows) for k in keys})


def timing(groups,records):
    reads,answers,delta=defaultdict(list),defaultdict(list),defaultdict(list)
    starts=[]
    sizes={}
    for g in groups:
        name=g["name"]
        rec=records[w.label(g)]
        starts.extend([rec["start"],rec["end"]])
        sizes[name]=dict(size=rec["size"],entries=rec["end"]["entries"],load_ns=rec["end"]["load_ns"])
        for a,x in zip(rec["writes"],g["writes"]):
            reads[x["wire"]["op"]].append(a)
        for i,(a,x) in enumerate(zip(rec["answers"],g["queries"])):
            answers["all"].append(a)
            if "prior" in a:
                b=rec["answers"][i^1]
                assert b["status"]=="fresh" and x["question"]==g["queries"][i^1]["wire"]["text"]
                answers["direct"].append(b)
                answers["review"].append(a)
                answers[a["status"]].append(a)
                if a["decision"]=="supported":
                    answers["supported_reviews"].append(a)
                for key in ("native_ns","complete_ns"):
                    delta[key].append(a[key]-b[key])
            if name=="old3" and x["label"]=="primary":
                answers["historical3"].append(a)
            if name in ("id","relation","ruling","scope") and x["label"]=="primary":
                answers["named_logs"].append(a)
    queries={}
    for name,rows in answers.items():
        fields=("first_ns","complete_ns","parse_ns","reason_ns","verify_ns","native_ns")
        queries[name]=dict(stats(rows,fields),
            p95_ns=sorted(x["complete_ns"] for x in rows)[(95*len(rows)-1)//100],
            residual_ns=median(x["complete_ns"]-x["native_ns"] for x in rows),
            zero_times={k:sum(x[k]==0 for x in rows) for k in fields})
    return dict(writes={k:stats(xs,("read_ns","save_ns")) for k,xs in reads.items()},
                queries=queries,paired_review_minus_direct={k:median(xs) for k,xs in delta.items()},
                startup=stats(starts,("launch_ns","load_ns")),last_reload=sizes)


def pending(groups,records):
    """How often did the citation alone prevent an answer?"""
    g,=[x for x in groups if x["name"]=="worlds"]
    z=Counter()
    for i,x in enumerate(g["writes"]):
        rows=x["rows"]
        options=list(w.o.worlds(rows))
        if rows[0][0]!="closed" or len(options)==1:
            continue
        z["reports"]+=1
        for j,k in enumerate(w.STEPS):
            a=records[w.label(g)]["answers"][i*len(w.STEPS)+j]
            z[a["reason"] or "pass"]+=1
            if k in w.o.OPS and a["reason"]=="pending":
                alternatives=[w.o.numeric(k,xs) for xs in options]
                if len({value for value,_ in alternatives})==1:
                    assert len({tuple(ids) for _,ids in alternatives})>1
                    z["citations_only"]+=1
    return z


def samples(groups,records):
    for g in groups:
        if g["name"] in v.OLD or g["name"]=="timelines":
            continue
        ids={"x193"} if g["name"]=="worlds" else {"g0","b0"}
        rec=records[w.label(g)]
        docs=[dict(request=x["wire"],loaded=y) for x,y in zip(g["writes"],rec["loaded"])
              if x["wire"]["id"] in ids]
        responses=[dict(request=x["wire"],response=v.plain(a))
                   for x,a in zip(g["queries"],rec["answers"])
                   if x["wire"]["id"] in ids or ("prior" in a and a["prior"]["basis"][0] in ids)]
        yield dict(phase=w.label(g),documents=docs,responses=responses)


def summarize(path):
    assert r.sha(OUT/"records.lock")==SEAL and r.load(OUT/"records.lock")==m.inventory()
    assert r.sha(OUT/"freeze.json")==FREEZE
    frozen=r.load(OUT/"freeze.json")
    m.baseline()
    assert frozen["source"]==m.sources() and frozen["helper"]==m.HELPER
    groups=w.phases(path)
    assert frozen["phases"]==w.manifest(groups)
    numbers={k:sum(len(g[k]) for g in groups) for k in ("queries","writes","reject")}
    totals=dict(**numbers,seal=SEAL,freeze=FREEZE,binaries=frozen["binaries"],
                phases=frozen["phases"],health=receipt(groups,frozen),timing={})
    for dev in m.DEVICES:
        records={w.label(g):r.load(OUT/dev/(w.label(g)+".json")) for g in groups}
        observations={k:v.observation(x) for k,x in records.items()}
        assert totals.setdefault("observations",observations)==observations
        report=v.results(groups,records)
        digest=r.digest(r.encoded(report))
        assert totals.setdefault("evaluation",digest)==digest
        if dev=="host":
            totals["failures"]=Counter(name+"/"+issue for name,i,issue in report.pop("faults"))
            totals.update(report)
            totals["pending"]=pending(groups,records)
            examples=list(samples(groups,records))
        if dev!="san":
            totals["timing"][dev]=timing(groups,records)
    return totals,examples


if __name__=="__main__":
    assert __debug__
    action,path=sys.argv[1:]
    totals,examples=summarize(Path(path))
    for name,data in (("results.json",(json.dumps(totals,sort_keys=True,indent=2)+"\n").encode()),
                      ("examples.jsonl",b"".join(map(r.encoded,examples)))):
        if action=="export":
            with (HERE/name).open("xb") as f:
                f.write(data)
        else:
            assert action=="check"
        assert (HERE/name).read_bytes()==data
        print(name,r.digest(data))
    print(totals["queries"],"answers",totals["health"])
    print("Reviews",dict(totals["reviews"]["total"]))
    print("Failures",dict(totals["failures"]))
