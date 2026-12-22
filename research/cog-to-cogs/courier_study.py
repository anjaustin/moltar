"""Prospective courier controls for the two-option conflict counter."""
import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median
import tempfile
import time

from conflict import minimum_errors
from fact_study import now, reviews, save
import natural
from remedy_study import load
from study import GEN, HERE, run, sha
import switch
import switch_study as prior


def exhaustive():
    counts = Counter()
    for values in product(("a", "b", None), repeat=4):
        result = minimum_errors(["a", "b"], values)
        distances = [sum(x is not None and x != y for x, y in zip(values, pattern))
                     for pattern in ("abba", "baab")]
        assert min(distances) == result["bound"]
        assert result == minimum_errors(["b", "a"], values)
        assert result["state"] == ("flag" if min(distances) else "defer" if None in values else "consistent")
        counts[result["state"]] += 1
    assert counts["consistent"] == 2 and sum(counts.values()) == 81
    return counts


def groups():
    q = "Who is the courier?"
    past = {tuple(sorted(view)) for question, a, b in prior.fixtures() if question == q
            for view in switch.construct(q, [a,b])[1]}
    result, current, names_used = [], set(), set()
    cells = Counter()
    for row in (HERE/"couriers.jsonl").read_bytes().splitlines():
        x, y, a, b, pos, order = json.loads(row)
        rule = f"The {x} badge belongs to {a} and the {y} badge belongs to {b}."
        fact = f"The courier wears the {(x,y)[pos]} badge."
        docs = [fact,rule] if order else [rule,fact]
        names, views = switch.construct(q,docs)
        assert views[0] == docs and names == sorted([a,b])
        cells[x,y,pos,order] += 1
        names_used.update(names)
        current.update(tuple(sorted(v)) for v in views)
        result.append(dict(question=q,views=views,names=names))
    colors = {(x,y) for x,y,_,_ in cells}
    assert len(colors) == 4 and len(names_used) == 32
    assert cells == {(x,y,j,k):1 for x,y in colors for j,k in product(range(2),repeat=2)}
    assert len(current)==64 and current.isdisjoint(past)
    return result


def design(out, *tools):
    original = prior.frozen(out, *tools)
    sources = dict(original["sources"])
    sources.update({p:sha(HERE/p) for p in ("COURIER.md","couriers.jsonl","conflict.py","courier_study.py",
                                            "switch_results.jsonl")})
    return dict(main=original["main"], sources=sources, groups=groups(), controls=exhaustive())


def predict(names, replies):
    original = switch.monitor(names, replies)
    return original, minimum_errors(names, original["values"])


def read_runs(out, inputs):
    data = []
    for i,g in enumerate(inputs,2):
        replies, clocks, rows = prior.audit(out,i,g)
        original, count = predict(g["names"], replies)
        data.append(dict(rows=rows,native_ns=clocks,decision=original,count=count))
    return data


def time_observer(inputs, records):
    args = [(g["question"],g["views"][0],[r["answer"] for r in rec["rows"]])
            for g,rec in zip(inputs,records)]
    timings = []
    for rep in range(10):
        for i in range(len(args))[::-1 if rep%2 else 1]:
            question,docs,replies = args[i]
            start = time.perf_counter_ns()
            names,views = switch.construct(question,docs)
            mid = time.perf_counter_ns()
            original,count = predict(names,replies)
            end = time.perf_counter_ns()
            assert views == inputs[i]["views"]
            assert original == records[i]["decision"] and count == records[i]["count"]
            timings.append([i,mid-start,end-mid])
    return timings


def hashes(out):
    names = ["freeze.json","predictions.json","costs.json"]
    return {p:sha(out/p) for p in names+[f"{i}-{j}.json" for i in range(2,18) for j in range(4)]}


def collect(out, binaries, data, libs):
    stamp = load(out/"freeze.json")
    assert stamp == dict(utc=stamp["utc"], **design(out,binaries,data,libs))
    env = natural.settings(binaries,out)
    for i,g in enumerate(stamp["groups"],2):
        for j,ranked in enumerate(g["views"]):
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                raw = run([binaries/"cog-distinction",data/GEN,g["question"],*ranked,tmp,str((i+j)%2)],env)
                trace = list(map(json.loads,raw.splitlines()))
                for row in trace:
                    row["snapshot"] = (Path(tmp)/f"{row['inspect']}.v3").read_bytes().hex()
                save(out/f"{i}-{j}.json",trace)
    assert stamp == dict(utc=stamp["utc"], **design(out,binaries,data,libs))
    records = read_runs(out,stamp["groups"])
    save(out/"predictions.json",records)
    save(out/"costs.json",time_observer(stamp["groups"],records))
    save(out/"observations.json",hashes(out))
    print("Observed",sha(out/"observations.json"))
    replay(out)


def evaluate(records, grades):
    result = prior.score(records,grades,"decision")
    counts, pairs = Counter(), Counter()
    for rec,marks in zip(records,grades):
        bound = rec["count"]["bound"]
        state = rec["count"]["state"]
        errors = 4-marks.count("S")
        counts[state] += 1
        counts["failures"] += errors
        counts["lower_bound"] += bound
        counts["violations"] += bound > errors
        counts["flag_correct_original"] += state=="flag" and marks[0]=="S"
        counts["consistent_failure"] += state=="consistent" and bool(errors)
        counts["consistent_success"] += state=="consistent" and not errors
        counts["false_flag"] += state=="flag" and not errors
        counts["deferred_failure"] += state=="defer" and bool(errors)
        values = rec["decision"]["values"]
        for a,b in combinations(range(4),2):
            if None in (values[a],values[b]):
                label = "defer"
            else:
                flip = (a in (0,3)) != (b in (0,3))
                label = "consistent" if (values[a]!=values[b])==flip else "flag"
            pairs[f"{label}_{int(marks[a]=='S')+int(marks[b]=='S')}"] += 1
    return dict(original=result, count=counts, all_pairs=pairs)


def replay(out,lock=False):
    stamp = load(out/"freeze.json")
    assert stamp == dict(utc=stamp["utc"],**design(out)) and hashes(out)==load(out/"observations.json")
    records = read_runs(out,stamp["groups"])
    assert records==load(out/"predictions.json")
    sheet = dict(natural.sheet_key(r,r["answer"]) for record in records for r in record["rows"])
    assert len(sheet)==64
    marks = reviews(out,[dict(sorted(sheet.items()))],lock)
    if marks is None:
        return
    assert set(marks.values()) <= {"S","C","C!","M"}
    grades = [[marks[natural.sheet_key(r,r["answer"])[0]] for r in rec["rows"]] for rec in records]
    report = evaluate(records, grades)
    costs = load(out/"costs.json")
    assert [i for i,a,b in costs if a>0 and b>0]==[i for j in range(10) for i in range(16)[::-1 if j%2 else 1]]
    report["median_ns"] = dict(base=median(r["native_ns"][0] for r in records),
                               extra=median(sum(r["native_ns"][1:]) for r in records),
                               construct=median(a for _,a,b in costs), compare=median(b for _,a,b in costs))
    lines = [dict(question=g["question"],docs=g["views"][0],answers=[r["answer"] for r in rec["rows"]],
                  decision=rec["decision"],count=rec["count"],grades=grade)
             for g,rec,grade in zip(stamp["groups"],records,grades)]
    data = "".join(json.dumps(line,separators=(",",":"),ensure_ascii=False)+"\n" for line in lines).encode()
    if lock:
        save(out/"results.json",report)
        with (out/"courier_results.jsonl").open("xb") as f:
            f.write(data)
    assert load(out/"results.json")==report and (out/"courier_results.jsonl").read_bytes()==data
    print(report)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze","collect","lock","replay"))
    parser.add_argument("out",type=Path)
    for k in ("bin","data","libs"):
        parser.add_argument("--"+k,type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode in ("freeze","collect"):
        if not (args.bin and args.data and args.libs):
            parser.error("Supply --bin, --data, --libs")
        spec = out,args.bin.resolve(),args.data.resolve(),args.libs.resolve()
        if args.mode=="freeze":
            stamp = design(*spec)
            out.mkdir(mode=0o700)
            (out/"reviews").mkdir()
            save(out/"freeze.json",dict(utc=now(),**stamp))
            print("Frozen",sha(out/"freeze.json"))
        else:
            collect(*spec)
    else:
        replay(out,args.mode=="lock")
