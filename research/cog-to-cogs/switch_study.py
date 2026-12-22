"""Blinded follow-up: generate the three contrast requests from one input."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import tempfile
import time

import distinction as d
from fact_study import now, save, reviews
import natural
from study import HERE, GEN, sha, run
import switch


def fixtures():
    return list(map(json.loads,(HERE/"switch.jsonl").read_bytes().splitlines()))


def rejected():
    (t,r,s),(b,u,v),*rest = fixtures()
    h,a,f = rest[-4]
    return [(t,[r]), (t,[r,s,"Other."]), (t,[r+" Unless cancelled.",s]),
            (t,[r.replace("Welsh","English"),s]), (t,[r.replace("even","odd"),s]),
            (t,[r,"Today is 30 June."]), (t,[r,"Today is 00 June."]),
            (b,[u,v.replace(":05",":15")]), (b,[u,v.replace(":05",":60")]),
            (b,[u,v.replace("M at","A at")]), (b,[u.replace("Knoll","Moss"),v]),
            (b,[u.replace("bus M","bus K"),v.replace("M at","K at")]),
            (h,[a,f.replace("red","purple")]), (h,[a.replace("blue","red"),f]),
            (h,[a.replace("Nora","Felix"),f]), (h,[a,f+" Possibly."]), ("Who?",[a,f])]


def design(out):
    assert all(switch.construct(q,docs) is None for q,docs in rejected())
    old = {(c["question"], *sorted(c["docs"])) for c in d.cases()}
    groups, unique = [], set()
    for i,(q,x,y) in enumerate(fixtures()):
        names, views = switch.construct(q,[x,y])
        assert views[0]==[x,y] and len(set(map(tuple,views)))==4
        for pair in views:
            key = q,*sorted(pair)
            assert i<2 or key not in old
            assert key not in unique
            unique.add(key)
        groups.append(dict(question=q,views=views,names=names))
    assert len(groups)==14
    return dict(main=sha(out.parent/"freeze.json"),previous=sha(out.parent/"previous.json"),
                groups=groups,rejected=list(map(list,rejected())),sources={s:sha(HERE/s) for s in (
                    "SWITCH.md","switch.jsonl","switch.py","switch_study.py","relation.py","distinction.py")})


def frozen(out,binaries=None,data=None,libs=None):
    meta = d.load(out.parent/"freeze.json")
    assert all(meta[k]==v for k,v in d.fixed(out.parent).items())
    if binaries:
        assert all(meta[k]==v for k,v in d.tools(binaries,data,libs).items())
    return design(out)


def audit(out, i, group):
    old = d.load(out.parent/"previous.json")
    replies, clocks, rows = [], [], []
    for j,ranked in enumerate(group["views"]):
        c = dict(question=group["question"],docs=ranked[::-1])
        traces = d.load(out/f"{i}-{j}.json")
        assert [t["inspect"] for t in traces]==[(i+j)%2,1-(i+j)%2]
        plain,scan = sorted(traces,key=lambda t:t["inspect"])
        assert plain["native_ns"]>0 and 0<scan["scan_ns"]<scan["native_ns"]
        assert not plain["probabilities"] and not plain["scan_ns"]
        for key in plain.keys() | scan.keys():
            if key not in ("inspect","native_ns","scan_ns","probabilities"):
                assert plain[key]==scan[key]
        assert scan["passages"]==[1,0] and scan["view"]==0 and scan["stop"]==1
        assert len(scan["probabilities"])==len(scan["ids"])==len(scan["pieces"])+1
        assert all(0<p<=1 for p in scan["probabilities"]) and scan["draft_hex"]=="".join(scan["pieces"])
        raw = dict(scan,ends=list(d.accumulate(len(s)//2 for s in scan["pieces"])))
        if i<2 and j==0:
            assert all(raw[n]==old[("58","70")[i]][n] for n in (*natural.FIELDS,"snapshot"))
        text = natural.raw_case(c,raw)
        replies.append(text)
        clocks.append(plain["native_ns"])
        rows.append(dict(**c,answer=text))
    return replies,clocks,rows


def records(out,groups):
    results = []
    for i,g in enumerate(groups):
        replies, clocks, rows = audit(out,i,g)
        results.append(dict(rows=rows,native_ns=clocks,
                            decision=switch.monitor(g["names"],replies),
                            literal=switch.monitor(g["names"],replies,True)))
    return results


def costs(groups,results):
    args = [(g["question"],g["views"][0],[r["answer"] for r in res["rows"]]) for g,res in zip(groups,results)]
    rows = []
    for rep in range(10):
        for i in range(14)[::-1 if rep%2 else 1]:
            q,docs,answers = args[i]
            start = time.perf_counter_ns()
            names,views = switch.construct(q,docs)
            middle = time.perf_counter_ns()
            state = switch.monitor(names,answers)
            elapsed = time.perf_counter_ns()-middle
            assert views==groups[i]["views"] and state==results[i]["decision"]
            rows.append([i,middle-start,elapsed])
    return rows


def collect(out,binaries,data,libs):
    stamp = d.load(out/"freeze.json")
    assert stamp==dict(utc=stamp["utc"],**frozen(out,binaries,data,libs))
    env = natural.settings(binaries,out)
    for i,g in enumerate(stamp["groups"]):
        for j,ranked in enumerate(g["views"]):
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                raw = run([binaries/"cog-distinction",data/GEN,g["question"],*ranked,tmp,str((i+j)%2)],env)
                trace = list(map(json.loads,raw.splitlines()))
                for row in trace:
                    row["snapshot"] = (Path(tmp)/f"{row['inspect']}.v3").read_bytes().hex()
                save(out/f"{i}-{j}.json",trace)
    assert stamp==dict(utc=stamp["utc"],**frozen(out,binaries,data,libs))
    results = records(out,stamp["groups"])
    save(out/"predictions.json",results)
    save(out/"costs.json",costs(stamp["groups"],results))
    save(out/"observations.json",hashes(out))
    print("Observed",sha(out/"observations.json"))
    replay(out)


def hashes(out):
    return {p:sha(out/p) for p in ["freeze.json","predictions.json","costs.json",
                                   *(f"{i}-{j}.json" for i in range(14) for j in range(4))]}


def score(records,grades,arm):
    result = Counter()
    pairs = [Counter() for _ in range(3)]
    for record,marks in zip(records,grades):
        ok = [x=="S" for x in marks]
        state = record[arm]["state"]
        result[state] += 1
        result["correct_original"] += ok[0]
        result["correct_answers"] += sum(ok)
        result["correct_squares"] += all(ok)
        result["flag_correct_original"] += state=="flag" and ok[0]
        result["false_flag"] += state=="flag" and all(ok)
        result["consistent_failure"] += state=="consistent" and not all(ok)
        for i,check in enumerate(record[arm]["checks"]):
            outcome = check if check in ("defer","consistent") else "flag"
            pairs[i][outcome+"_"+str(ok[0]+ok[i+1])] += 1
    return dict(summary=result,pairs=pairs)


def replay(out,lock=False):
    stamp = d.load(out/"freeze.json")
    assert stamp==dict(utc=stamp["utc"],**frozen(out)) and hashes(out)==d.load(out/"observations.json")
    results = records(out,stamp["groups"])
    assert d.load(out/"predictions.json")==results
    sheet = dict(natural.sheet_key(r,r["answer"]) for group in results for r in group["rows"])
    assert len(sheet)==56
    marks = reviews(out,[dict(sorted(sheet.items()))],lock)
    if marks is None:
        return
    assert set(marks.values()) <= {"S","C","C!","M"}
    grades = [[marks[natural.sheet_key(r,r["answer"])[0]] for r in item["rows"]] for item in results]
    assert grades[0][0]=="S" and grades[1][0]=="C"
    costs = d.load(out/"costs.json")
    assert [i for i,a,b in costs if a>0 and b>0]==[i for j in range(10) for i in range(14)[::-1 if j%2 else 1]]
    summary = dict(grades=grades)
    for k,start,end in (("historical",0,2),("tour",2,6),("bus",6,10),("badge",10,14),("fresh",2,14)):
        summary[k] = {arm:score(results[start:end],grades[start:end],arm) for arm in ("decision","literal")}
    summary["median_ns"] = dict(extra=median(sum(r["native_ns"][1:]) for r in results[2:]),
                               base=median(r["native_ns"][0] for r in results[2:]),
                               construct=median(a for i,a,b in costs if i>=2),
                               compare=median(b for i,a,b in costs if i>=2))
    lines = []
    for (q,x,y),group,grade in zip(fixtures(),results,grades):
        lines.append(json.dumps(dict(question=q,docs=[x,y],answers=[r["answer"] for r in group["rows"]],
                                     decision=group["decision"],literal=group["literal"]["checks"],grades=grade),
                                separators=(",",":"),ensure_ascii=False))
    data = ("\n".join(lines)+"\n").encode()
    if lock:
        save(out/"results.json",summary)
        with (out/"switch_results.jsonl").open("xb") as f:
            f.write(data)
    assert d.load(out/"results.json")==summary and (out/"switch_results.jsonl").read_bytes()==data
    print(summary["fresh"],summary["median_ns"])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","collect","lock","replay"))
    p.add_argument("out",type=Path)
    for arg in ("bin","data","libs"):
        p.add_argument("--"+arg,type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    if args.mode in ("freeze","collect"):
        if not (args.bin and args.data and args.libs):
            p.error("Supply --bin, --data, --libs")
        spec = out,args.bin.resolve(),args.data.resolve(),args.libs.resolve()
        if args.mode=="freeze":
            stamp = frozen(*spec)
            out.mkdir(mode=0o700)
            (out/"reviews").mkdir()
            save(out/"freeze.json",dict(utc=now(),**stamp))
            print("Frozen",sha(out/"freeze.json"))
        else:
            collect(*spec)
    else:
        replay(out,args.mode=="lock")
