"""Reconcile all three locks. Export a compact, replayable primary ledger."""
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import check3 as h

r,p,v,c,u = h.r,h.p,h.v,h.c,h.u
DEVICES = ("host","phone")
ROOTS = (r.OUT,c.OUT,h.OUT)
COMPACT = {
    "ledger.jsonl":"92d1c67563f3b65787f7f497e6557ca7db7acdf8bc3ef5d933c982cf73bcd991",
    "summary.json":"42cfefd6cd8c29d94817d051abb96bdee0dcb1b6dfbc31bd8e154e0ea09b8972",
}


def primary(data,panels,models):
    """One record per request, keeping regressions separate from first exposure."""
    old,prior,fresh=data
    refs=u.a.corrected(old)
    for study,rows in enumerate((old["train"]+old["dev"],prior,fresh)):
        for i,item in enumerate(rows):
            if study:
                key,qa,op,variants=item
            else:
                key,original,qa=item
                op=v.direct(qa)
                variants=[v.first_variants(original,refs[original],k) for k in ("original","shift")]
            for side,(text,events) in enumerate(variants):
                index=2*i+side
                name=("base","winner")[side] if study else ("original","shift")[side]
                group="primary" if study else ("train","dev")[i//50]
                label,targets=h.s.labels(qa,side) if not study or not side else (None,set())
                record=dict(panel=study+1,i=index,report=key,op=op,source=r.digest(text),events=events,
                            first=label,targets=sorted(targets),
                            drafts=[models[study][d][index]["answer"] for d in DEVICES],readers=[])
                for archive in panels[study]:
                    docs,replies,_=archive[name]
                    x=replies[group][i if study else i%50]
                    doc=docs[x["subject"]]
                    assert doc["source"]==record["source"] and x["op"]==op
                    observed=[(f[4],f[1] if f[0]=="made" else -f[1]) for f in doc["facts"]]
                    citations=[doc["facts"][j][4] for _,_,js in x["sources"] for j in js]
                    record["readers"].append(dict(answer=x["answer"],citations=citations,
                        incomplete=doc["incomplete"],observed=observed,
                        supported=v.correct_answer(x,doc,events,op)))
                yield record


def tally(records):
    """Independent min/max and positional check. No DROP data or binaries needed."""
    assert len(records)==600
    counts={}
    for j,rec in enumerate(records):
        study,i=divmod(j,200)
        assert (rec["panel"],rec["i"])==(study+1,i)
        assert len(rec["readers"])==3-study and len(rec["drafts"])==2
        events=rec["events"]
        assert rec["op"] in ("min","max")
        assert [at for at,n in events]==sorted({at for at,n in events})
        eligible=[n for _,n in events if n>0]
        answer=(max if rec["op"]=="max" else min)(eligible)
        winners=[at for at,n in events if n==answer]
        if i%2:
            assert (rec["report"],rec["op"])==(prev["report"],prev["op"])
            assert rec["source"]!=prev["source"]
            if study:
                assert len(events)==len(prev["events"])
                changes=[(a,b) for a,b in zip(prev["events"],events) if a!=b]
                (before,after),=changes
                assert before[0]==after[0] and 0<before[1]!=prior_answer
                assert after[1]==answer==prior_answer+(1 if rec["op"]=="max" else -1)
        else:
            prev=rec
            prior_answer=answer
        for version,row in enumerate(rec["readers"],study+1):
            key=f"panel{study+1}{'AB'[i//100]}_v{version}"
            z=counts.setdefault(key,Counter())
            ok=row["answer"]==str(answer) and row["citations"]==winners
            defer=row["answer"]==p.DEFER
            assert ok==row["supported"]
            assert not row["incomplete"] or defer
            if defer:
                assert not row["citations"]
            else:
                made=[n for _,n in row["observed"] if n>0]
                chosen=(max if rec["op"]=="max" else min)(made)
                assert row["answer"]==str(chosen)
                assert row["citations"]==[a for a,n in row["observed"] if n==chosen]
            z["right"]+=ok
            z["correct_number"]+=row["answer"]==str(answer)
            z["unsupported"]+=not ok and not defer
            z["defer"]+=defer
            z["inventory"]+=not row["incomplete"] and row["observed"]==events
            z["pair"]+=bool(i%2 and ok and prev["readers"][version-study-1]["supported"])
            z["label"]+=row["answer"] in rec["targets"]
            z["first"]+=row["answer"]==rec["first"]
            z["source_label"]+=str(answer) in rec["targets"]
            z["no_change"]+=bool(i%2 and prior_answer==answer)
            for dev,out,previous in zip(DEVICES,rec["drafts"],prev["drafts"]):
                exact=out==str(answer)
                complete=h.prose(out,rec["op"],answer)
                z[dev+"_exact"]+=exact
                z[dev+"_lost"]+=exact and not ok
                z[dev+"_prose"]+=complete
                z[dev+"_lost_prose"]+=complete and not ok
                z[dev+"_exact_pairs"]+=bool(i%2 and exact and previous==str(prior_answer))
                z[dev+"_prose_pairs"]+=bool(i%2 and complete and h.prose(previous,rec["op"],prior_answer))
    return counts


def extra(data,panels):
    counts={}
    for study,series in enumerate(panels):
        for version,archive in enumerate(series,study+1):
            z=counts[f"panel{study+1}_v{version}"]=Counter()
            for side,name in enumerate(("base","winner") if study else ("original","rotate")):
                docs,replies,_=archive[name]
                if study:
                    items=[row[-1][side] for row in data[study]]
                else:
                    items=[v.first_variants(text,ev,name) for text,ev in u.a.corrected(data[0]).items()]
                for i,(text,events) in enumerate(items):
                    doc=docs[("r" if study else "g")+str(i)]
                    assert doc["source"]==r.digest(text)
                    z["inventory"]+=v.correct_inventory(doc,events)
                    for j,op in enumerate(p.OPS):
                        row=replies["extra"][i*7+j]
                        assert row["op"]==op
                        ok=v.correct_answer(row,doc,events,op)
                        z["right" if ok else "defer" if row["decision"]=="defer" else "unsupported"]+=1
                        z["correct_number"]+=row["answer"]==str(v.value(events,op))
    return counts


def events(ledger):
    """Count signed positions once per source, including partial readings."""
    counts={}
    for study in range(1,4):
        docs={x["source"]:x for x in ledger if x["panel"]==study}
        for version in range(study,4):
            z=counts[f"panel{study}_v{version}"]=Counter()
            for x in docs.values():
                row=x["readers"][version-study]
                seen=set(map(tuple,row["observed"]))
                target=set(map(tuple,x["events"]))
                z["expected"]+=len(target)
                z["recovered"]+=len(target&seen)
                z["spurious"]+=len(seen-target)
                z["missing"]+=len(target-seen)
                z["marked_incomplete"]+=row["incomplete"]
                z["usable_exact"]+=not row["incomplete"] and target==seen
    return counts


def wide(old,versions):
    # Additional reviewed paragraphs with at least one approval. Others
    # remain deferrals. Do not impute their answers from the benchmark.
    other={93:[31,40,47,23,46,48],110:[23,27],116:[27,21,25],118:[30,27,39],
           119:[51,50,22],124:[33,36,28,35],131:[49,22],133:[33],
           149:[47,24,55,38,37],185:[23,33,24,31]}
    refs=u.a.corrected(old)
    _,docs,_=next(p.phases(old))
    for i,values in other.items():
        text=docs[i]["text"]
        positions=[x.start() for x in re.finditer(
            rb"\b\d{2}(?=(?:(?:-yard)? and a \d{2})?[- ]yard field goal\b)",text.encode(),re.I)]
        assert [int(text.encode()[j:j+2]) for j in positions]==values
        refs[text]=list(zip(positions,values))
    counts={}
    for version,archive in enumerate(versions,1):
        z=counts[f"v{version}"]=Counter()
        ledger,replies,_=archive["original"]
        for (_,text,qa),row in zip(old["wide"],replies["wide"]):
            label,targets=h.s.labels(qa,0)
            z["label"]+=row["answer"] in targets
            z["first"]+=row["answer"]==label
            z["operator"]+=row["op"]!="unsupported"
            if row["decision"]=="defer":
                z["defer"]+=1
                continue
            q=qa["question"].lower()
            op=next(o for phrase,o in (("longer","range"),("total yards","sum"),
                    ("how many field goals","count"),("longest","max"),("shortest","min"),
                    ("first","first"),("last","last")) if phrase in q)
            doc=ledger[row["subject"]]
            assert doc["source"]==r.digest(text)
            z["right" if v.correct_answer(row,doc,refs[text],op) else "unsupported"]+=1
    return counts


def overlap(old, archive):
    """How much of the wider sample is new, and which stage declined?"""
    primary={(t,q["question"]) for _,t,q in old["dev"]}
    texts={t for t,_ in primary}
    docs,answers,_=archive["original"]
    breakdown=Counter()
    assert len(answers["wide"])==len(old["wide"])
    for (_,text,qa),row in zip(old["wide"],answers["wide"]):
        scope=("repeat" if (text,qa["question"]) in primary else
               "same_text" if text in texts else "other_text")
        doc=docs[row["subject"]]
        assert doc["source"]==r.digest(text)
        if row["op"]=="unsupported":
            assert row["decision"]=="defer"
            breakdown["unsupported_question"]+=1
        elif row["decision"]=="defer":
            assert doc["incomplete"]
            breakdown["incomplete_source"]+=1
        else:
            breakdown["answered_"+scope]+=1
    return breakdown


def sensitivity(rows, archive):
    """Alternate reading of the disputed play only. Never change the ledger."""
    counts=Counter()
    for i,(key,_,op,variants) in enumerate(rows):
        pair=[]
        for (_,events),name in zip(variants,("base","winner")):
            if key=="nfl_2243":
                assert i==50 and events[4]==(715,35)
                events=events[:4]+events[5:]
            docs,replies,_=archive[name]
            doc=docs[f"r{i}"]
            pair.append(v.correct_answer(replies["primary"][i],doc,events,op))
            counts["inventory"]+=v.correct_inventory(doc,events)
            for j,operation in enumerate(p.OPS):
                row=replies["extra"][7*i+j]
                counts["extra"]+=v.correct_answer(row,doc,events,operation)
        counts["right"]+=sum(pair)
        counts["pairs"]+=all(pair)
    return counts


def measurements():
    results={}
    for trial,base in enumerate(ROOTS,1):
        for dev in DEVICES:
            rec=[r.load(base/dev/(k+".json")) for k in
                 (("original","shift") if trial==1 else ("base","winner"))]
            rows=[x for d in rec for key in (("train","dev") if trial==1 else ("primary",))
                  for x in d["replies"][key]]
            model=[r.load(base/dev/f"draft-{i}.json") for i in range(200)]
            assert len(rows)==len(model)==200
            pre=[d["writes"] for d in rec]
            if trial==1:
                pre.append(r.load(base/dev/"rotate.json")["writes"])
            writes=[w for block in pre for w in block]
            z=results[f"run{trial}_{dev}"]=dict(
                read_ns=median(w["read_ns"] for w in writes),publish_ns=median(w["save_ns"] for w in writes),
                reload_ns=[d["end"]["load_ns"] for d in rec],sizes=[d["size"] for d in rec],
                max_prompt=max(len(x["prompt"]) for x in model),max_answer=max(len(x["tokens"]) for x in model),
                eog=Counter(str(x["eog"]) for x in model))
            groups={"model":model,"store":rows}
            if trial==3:
                groups["sentence"]=[x for d in rec for x in d["replies"]["sentence"]]
                launch=r.load(base/dev/"starts.json")
                z["store_launch_ns"]=median(t for _,t in launch[:-1])
                z["model_launch_ns"]=launch[-1][1]
            for group,items in groups.items():
                assert all(0<x["first_ns"]<=x["complete_ns"] for x in items)
                stats=z[group]={k:median(x[k] for x in items) for k in
                     ("first_ns","complete_ns","native_ns","parse_ns","reason_ns") if k in items[0]}
                stats["peak_bytes"]=max(x["peak_bytes"] for x in items)
                stats["residual_ns"]=median(x["complete_ns"]-x["native_ns"]+x.get("writes_ns",0) for x in items)
                stats["p95_complete_ns"]=sorted(x["complete_ns"] for x in items)[189]
            if dev=="phone":
                states=[r.load(f)["state"] for f in (base/dev).glob("*.json") if f.name!="starts.json"]
                assert all(s["Thermal Status"]=="0" and s["BatteryLevelLow"]=="false" for s in states)
                temps=[int(s["temperature"]) for s in states]
                z["battery_temperature_tenths"]=[min(temps),max(temps)]
                z["health_samples"]=len(states)
    return results


def full(path):
    with contextlib.redirect_stdout(io.StringIO()):
        _,first,m1=c.replay.first(path)
        _,_,m2,legacy,second=u.a.results.check(path)
        groups=u.data(path)
        third,m3=h.verify(groups)
    v3=third["host"]
    panels=[[first["host"],legacy["host"],v3["legacy"]],
            [second["host"],{k[6:]:v for k,v in v3["prior"].items()}],[v3["fresh"]]]
    ledger=list(primary(groups,panels,[m1,m2,m3]))
    print("run 3 wide",dict(overlap(groups[0],v3["legacy"])))
    print("run 3 without disputed event",dict(sensitivity(groups[2],v3["fresh"])))
    return ledger,dict(primary=tally(ledger),extra=extra(groups,panels),wide=wide(groups[0],panels[0]),
                       measurements=measurements(),locks=[r.sha(b/"records.lock") for b in ROOTS])


def compact(folder=HERE):
    for name,digest in COMPACT.items():
        assert r.sha(folder/name)==digest,name
    ledger=[json.loads(line) for line in (folder/"ledger.jsonl").read_bytes().splitlines()]
    info=r.load(folder/"summary.json")
    assert tally(ledger)==info["primary"]
    return ledger,info


if __name__=="__main__":
    if not __debug__:
        sys.exit("Verification requires Python assertions")
    if len(sys.argv)==1:
        ledger,stats=compact()
    else:
        action,path=sys.argv[1:]
        ledger,stats=full(Path(path))
        if action=="export":
            with (HERE/"ledger.jsonl").open("xb") as f:
                f.writelines(r.encoded(x) for x in ledger)
            with (HERE/"summary.json").open("x") as f:
                print(json.dumps(stats,indent=2,sort_keys=True),file=f)
        else:
            assert action=="check"
        assert (HERE/"ledger.jsonl").read_bytes()==b"".join(map(r.encoded,ledger))
        assert compact()[1]==stats
    for key,z in stats["primary"].items():
        print(key,*(f"{k}={z[k]}" for k in ("right","pair","defer","unsupported","inventory","label")))
    for k in ("wide","extra"):
        print(k,json.dumps(stats[k],sort_keys=True))
    print("events",json.dumps(events(ledger),sort_keys=True))
