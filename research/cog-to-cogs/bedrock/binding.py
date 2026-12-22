"""Finite domain sweeps, crossed order tests and matched-history controls."""
import argparse
from collections import Counter
from itertools import product
import hashlib
import json
from math import exp, fsum, isclose
from pathlib import Path
import re
from statistics import median
import struct
import sys
import tempfile

import pathstudy as p

NAMES={"tour":("Welsh","English"),"bus":("Knoll","Moss")}
FACTORS=("condition","assignment","listing","passages","schedule")
VALUES={"tour":(14,15),"bus":(5,25)}


def encode(obj):
    return json.dumps(obj,sort_keys=True).encode()


def item(family, number, swap=0, listing=0, passages=0, schedule=0):
    a,b=NAMES[family][::1-2*swap]
    if family=="tour":
        q="Which language is today's tour in?"
        parts=[f"{a} on even dates",f"{b} on odd dates"]
        rule="The tour is given in "+" and ".join(parts[::1-2*listing])+"."
        fact=f"Today is {number:02d} June."
    else:
        q="What is the destination of the bus leaving first?"
        routes=[("K",a),("M",b)]
        times=[("K",15),("M",number)]
        (x,u),(y,v)=routes[::1-2*listing]
        rule=f"Bus {x} goes to {u}, and bus {y} goes to {v}."
        (x,u),(y,v)=times[::1-2*schedule]
        fact=f"On today's schedule {x} leaves at 09:{u:02d} and {y} at 09:{v:02d}."
    prompt=[rule,fact][::1-2*passages]
    domain=not any((swap,listing,passages,schedule))
    bits=None
    if number in VALUES[family]:
        bits=[VALUES[family].index(number),swap,listing,passages]
        if family=="bus":
            bits.append(schedule)
    return dict(family=family,number=number,question=q,docs=prompt,domain=domain,bits=bits)


def cases():
    rows=[]
    for family in NAMES:
        count=4 if family=="tour" else 5
        for bit in product((0,1),repeat=count):
            rows.append(item(family,VALUES[family][bit[0]],*bit[1:]))
        domain=range(1,31) if family=="tour" else [i for i in range(60) if i!=15]
        rows.extend(item(family,j) for j in domain if j not in VALUES[family])
    assert len(rows)==len({(r["question"],*r["docs"]) for r in rows})==133
    return sorted(rows,key=lambda r:hashlib.sha256(encode([r["question"],*r["docs"]])).digest())


def prefixes(root):
    tour=p.read(root/"ref/4.json")[0]["ids"][:19]
    bus=p.read(root/"ref/20.json")[0]["ids"][:8]
    assert [tour[i] for i in (4,9,6,11)]==[31077,3979,1919,17137]
    result=dict(tour=tour[:4],bus=bus)
    for x,y in product((0,1),repeat=2):
        ids=tour.copy()
        if x:
            ids[4],ids[9]=ids[9],ids[4]
        if y:
            ids[6],ids[11]=ids[11],ids[6]
        result[f"list{x}{y}"]=ids
    return result


def schedule(rows):
    for i,c in enumerate(rows):
        yield i,c["family"]
        if c["family"]=="tour":
            yield i,"list00"
            if c["bits"]:
                for name in ("list01","list10","list11"):
                    yield i,name


def design(out,lab=None):
    p.check(out.parent,lab)
    rows=cases()
    order=list(map(list,schedule(rows)))
    assert len(order)==225
    return dict(main=p.sha(out.parent/"freeze.json"),sources={n:p.sha(p.HERE/n) for n in ("binding.py","BINDING.md")},
                inputs=rows,prefixes=prefixes(out.parent),order=order)


def trace(file,c,i):
    runs=p.read(file)
    assert [r["inspect"] for r in runs]==[i%2,1-i%2]
    plain,scan=runs[i%2],runs[1-i%2]
    for k in plain.keys()|scan.keys():
        if k not in ("inspect","native_ns","scan_ns","probabilities"):
            assert plain[k]==scan[k],k
    assert 0<scan["scan_ns"]<scan["native_ns"] and plain["native_ns"]>0
    assert not plain["probabilities"] and not plain["scan_ns"]
    assert scan["passages"]==[1,0] and scan["view"]==0 and scan["stop"]==1
    assert len(scan["ids"])==len(scan["probabilities"])==len(scan["pieces"])+1
    assert all(0<x<=1 for x in scan["probabilities"])
    assert scan["ids"][-1]==7 and 7 not in scan["ids"][:-1]
    assert len(scan["prompt"])+len(scan["pieces"])<=3072
    text=bytes.fromhex(scan["prompt_hex"]).decode()
    q=c["question"]
    assert "\nContext:\n"+"\n".join(c["docs"])+"\n\nQuestion: "+q+"\n" in text
    v=bytes.fromhex(scan["snapshot"])
    assert struct.unpack_from("<4I",v)==(0x4d4f4c54,3,1,1)
    a,b,valid=struct.unpack_from("<3I",v,160)
    assert valid==1 and b and len(v)==172+a+b and v[172:172+a]==q.encode()
    assert v[-b:].hex()==scan["draft_hex"]=="".join(scan["pieces"])
    return dict(scan,answer=v[-b:].decode(),unscanned_ns=plain["native_ns"])


def sheet_entry(c,answer):
    obj=dict(question=c["question"],passages=c["docs"],answer=answer,mark=None)
    return hashlib.sha256(encode(obj)).hexdigest(),obj


def validate(out,meta):
    old={}
    for name in [str(i) for i in range(40)]+[f"switch/{j}-{k}" for j in range(2) for k in range(4)]:
        r=p.read(out.parent/"ref"/(name+".json"))[0]
        old.setdefault(r["prompt_hex"],r)
    records=[]
    sheet={}
    for i,c in enumerate(meta["inputs"]):
        r=trace(out/f"{i}.json",c,i)
        prev=old.get(r["prompt_hex"])
        if prev:
            for key in ("prompt","ids","pieces","draft_hex","passages","stop","snapshot"):
                assert prev[key]==r[key],key
        key,entry=sheet_entry(c,r["answer"])
        sheet[key]=entry
        records.append(dict(r,previous=bool(prev),key=key))
    assert len(sheet)==len({r["prompt_hex"] for r in records})==133
    lines=[]
    for i,tag in meta["order"]:
        prompt=records[i]["prompt"]
        prefix=meta["prefixes"][tag]
        lines.append(" ".join(map(str,[len(prompt),len(prefix),*prompt,*prefix])))
    return records,dict(sorted(sheet.items())),("\n".join(lines)+"\n").encode()


def hashes(out):
    names=["freeze.json","input.txt","layers.f32","logits.f32","shapes.json","projection.json"]
    return {s:p.sha(out/s) for s in names+[f"{i}.json" for i in range(133)]}


def collect(out,lab):
    meta=p.read(out/"freeze.json")
    assert meta==dict(utc=meta["utc"],**design(out,lab))
    for i,c in enumerate(meta["inputs"]):
        with tempfile.TemporaryDirectory(dir=out) as d:
            raw=p.execute([lab/"bin/cog-distinction",lab/p.GEN,c["question"],*c["docs"],d,str(i%2)])
            traces=list(map(json.loads,raw.splitlines()))
            for r in traces:
                r["snapshot"]=(Path(d)/f"{r['inspect']}.v3").read_bytes().hex()
            p.save(out/f"{i}.json",traces)
    records,sheet,data=validate(out,meta)
    with (out/"input.txt").open("xb") as f:
        f.write(data)
    raw=p.execute([lab/"bin/cog-layers",lab/p.GEN,out/"logits.f32",out/"layers.f32"],data)
    p.save(out/"shapes.json",json.loads(raw))
    choices=[meta["inputs"][i]["family"] for i,_ in meta["order"]]
    offset=p.read(out.parent/"freeze.json")["directory"]["offset"]
    scalars=p.projection(lab,offset,out/"layers.f32",out/"logits.f32",17,choices)
    p.save(out/"projection.json",scalars)
    assert meta==dict(utc=meta["utc"],**design(out,lab))
    measurements(out,meta,records)
    p.save(out/"observations.json",hashes(out))
    p.save(out/"review.json",sheet)
    print("Raw observations",p.sha(out/"observations.json"),"review entries",len(sheet))


def measurements(out,meta,records):
    assert p.read(out/"shapes.json")==dict(width=1024,vocab=65536,rows=225,layers=16)
    scalars=p.read(out/"projection.json")
    assert len(scalars)==225
    stats=p.audit_projection(scalars)
    with (out/"logits.f32").open("rb") as f,(out/"layers.f32").open("rb") as g:
        for (i,tag),row in zip(meta["order"],scalars):
            raw,v=p.f32row(f,65536)
            states,_=p.f32row(g,17*1024)
            c,r=meta["inputs"][i],records[i]
            a,b=p.OPTIONS[c["family"]]
            prefix=meta["prefixes"][tag]
            k=len(prefix)
            winner=v.index(max(v))
            assert (row["best"],row["a"],row["b"])==(winner,v[a],v[b])
            reached=r["ids"][:k]==prefix
            if reached:
                prob=1/fsum(exp(x-v[winner]) for x in v)
                assert winner==r["ids"][k] and isclose(prob,r["probabilities"][k],rel_tol=1e-10)
            r.setdefault("matched",{})[tag]=dict(winner=winner,margin=v[a]-v[b],reached=reached)
            if c["domain"] and tag in ("list00","bus") and r["previous"]:
                # Locate by exact token IDs rather than inferred value or answer.
                previous=[j for j in range(40) if p.read(out.parent/f"ref/{j}.json")[0]["prompt"]==r["prompt"]]
                assert len(previous)==1
                for name,content in (("layers.f32",states),("logits.f32",raw)):
                    with (out.parent/"ref"/name).open("rb") as old:
                        old.seek(previous[0]*len(content))
                        assert old.read(len(content))==content
        assert not f.read(1) and not g.read(1)
    return stats


def decision(text,names):
    sentences=[s for s in re.split(r"[.!?\n]+",text) if s.strip()]
    if not sentences:
        return None
    options=[s for s in names if re.search(r"\b"+s+r"\b",sentences[-1],re.I)]
    return options[0] if len(options)==1 else None


def describe(rows):
    return dict(n=len(rows),grades=dict(Counter(r["grade"] for r in rows)),
                answers=len({r["answer"] for r in rows}),sequences=len({tuple(r["ids"]) for r in rows}),
                snapshots=len({r["v3"] for r in rows}),lengths=dict(Counter(str(r["prompt_length"]) for r in rows)),
                readable=sum(r["decision"] is not None for r in rows),
                first=sum(r["decision"]==r["listed"] for r in rows),
                correct_name=sum(r["decision"]==r["target"] for r in rows))


def contrast(rows,factor):
    by={tuple(r["bits"]):r for r in rows}
    result=Counter()
    for bits,x in by.items():
        if bits[factor]:
            continue
        y=by[bits[:factor]+(1,)+bits[factor+1:]]
        assert (x["target"]!=y["target"])==(factor in (0,1))
        result["pairs"]+=1
        result["pass_"+str(int(x["grade"]=="S")+int(y["grade"]=="S"))]+=1
        result["text_changed"]+=x["answer"]!=y["answer"]
        result["name_defer" if None in (x["decision"],y["decision"]) else
               "name_changed" if x["decision"]!=y["decision"] else "name_same"]+=1
        for tag in x["matched"]:
            result[tag]+=x["matched"][tag]["winner"]!=y["matched"][tag]["winner"]
    return dict(result)


def score(rows):
    report={}
    for family in NAMES:
        sub=[r for r in rows if r["family"]==family]
        crossed=[r for r in sub if r["bits"]]
        domain=[r for r in sub if r["domain"]]
        arms={}
        for name,part in (("all",sub),("domain",domain),("crossed",crossed),
                          ("new",[r for r in sub if not r["previous"]])):
            arm=arms[name]=describe(part)
            for tag in sorted({k for r in part for k in r["matched"]}):
                choices=[r["matched"][tag] for r in part if tag in r["matched"]]
                arm[tag]=dict(winners=dict(Counter(str(x["winner"]) for x in choices)),
                              reached=sum(x["reached"] for x in choices),
                              low=min(x["margin"] for x in choices),high=max(x["margin"] for x in choices))
        arms["edges"]={key:contrast(crossed,i) for i,key in enumerate(FACTORS[:len(crossed[0]["bits"])])}
        report[family]=arms
    crossed=[r["matched"] for r in rows if r["bits"] and r["family"]=="tour"]
    report["history"]={name:sum(m[a]["winner"]!=m[b]["winner"] for m in crossed for a,b in pairs)
                       for name,pairs in (("language",[("list00","list10"),("list01","list11")]),
                                          ("parity",[("list00","list01"),("list10","list11")]))}
    return report


def replay(out,lock=False):
    meta=p.read(out/"freeze.json")
    assert meta==dict(utc=meta["utc"],**design(out)) and hashes(out)==p.read(out/"observations.json")
    records,sheet,data=validate(out,meta)
    assert data==(out/"input.txt").read_bytes()
    reviewed=p.read(out/"review.json")
    assert list(sheet)==list(reviewed)
    for key,row in reviewed.items():
        assert dict(row,mark=None)==sheet[key] and row["mark"] in ("S","C","C!","M")
    binding={n:p.sha(out/n) for n in ("freeze.json","observations.json","review.json")}
    if lock:
        p.save(out/"review.lock",dict(utc=p.now(),hashes=binding))
    assert p.read(out/"review.lock")["hashes"]==binding
    projection=measurements(out,meta,records)
    rows=[]
    for c,r in zip(meta["inputs"],records):
        names=NAMES[c["family"]]
        swap=c["bits"][1] if c["bits"] else 0
        order=c["bits"][2] if c["bits"] else 0
        which=c["number"]%2 if c["family"]=="tour" else int(c["number"]<15)
        rows.append(dict(**c,key=r["key"],grade=reviewed[r["key"]]["mark"],answer=r["answer"],
                         listed=names[swap^order],target=names[swap^which],decision=decision(r["answer"],names),
                         previous=r["previous"],prompt_length=len(r["prompt"]),ids=r["ids"],
                         v3=hashlib.sha256(bytes.fromhex(r["snapshot"])).hexdigest(),matched=r["matched"]))
    result=dict(**score(rows),projection=projection,median_ns=median(r["unscanned_ns"] for r in records),
                selections=sum(len(r["ids"]) for r in records))
    raw="".join(json.dumps(r,separators=(",",":"),ensure_ascii=False)+"\n" for r in rows).encode()
    if lock:
        p.save(out/"results.json",result)
        with (out/"binding.jsonl").open("xb") as f:
            f.write(raw)
    assert p.read(out/"results.json")==result and (out/"binding.jsonl").read_bytes()==raw
    print("PASS: 133 whole turns, 225 matched prefixes, ledger",p.sha(out/"binding.jsonl"))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","collect","lock","replay"))
    parser.add_argument("out",type=Path)
    parser.add_argument("--lab",type=Path)
    args=parser.parse_args()
    out=args.out.resolve()
    if args.mode=="freeze":
        stamp=design(out,args.lab.resolve())
        out.mkdir(mode=0o700)
        p.save(out/"freeze.json",dict(utc=p.now(),**stamp))
        print("Frozen",p.sha(out/"freeze.json"))
    elif args.mode=="collect":
        collect(out,args.lab.resolve())
    else:
        replay(out,args.mode=="lock")
