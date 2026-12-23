"""Frozen evaluation. Keep errors, deferrals and losses separate."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import struct
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parent))
import workload as w

r,o=w.r,w.o
KINDS = ("opaque","bad_game","half","partial","closed","imported","bad_bridge","passed",
         "failed","quake","paint","made","missed","repeat","counts","void","pending","empty")
OPS = ("unsupported",*o.OPS,"","","","at_least","inspection","clearance")
FORMAT = {"record":1,"game":2,"remember":3}
OLD = ("old1","old2","old3","transfer","raw")


def plain(obj):
    return {k:v for k,v in obj.items() if k!="peak_bytes" and not k.endswith("_ns")}


def observation(rec):
    data = {k:[plain(x) for x in rec[k]] for k in ("writes","answers")}
    data.update({k:rec[k] for k in ("loaded","rejected","digest","size")})
    data.update({k:plain(rec[k]) for k in ("start","end")})
    return r.digest(r.encoded(data))


def pack(doc,request,index):
    raw=request["text"].encode()
    kind=FORMAT[request["op"]]
    key=request.get("key",request["id"])
    rev=1 if kind==3 else int(request["base"])+1
    assert (doc["source"],doc["id"],doc["revision"])==(r.digest(raw),key,rev)
    assert (key,rev) not in index
    rows=doc.get("rows",[])
    buf=struct.pack("<48s4I",key.encode(),kind,rev,len(raw),len(rows))
    if kind==3:
        claim=doc["claim"]
        book,version,head,end,cited=claim["basis"]
        assert book==request["id"] and version<=claim["through"]==int(request["base"])
        assert all(head<=i<end for i in cited) and cited==sorted(set(cited))
        mask=sum(1<<i for i in cited)
        buf+=struct.pack("<5IQI",index[book,version],head,OPS.index(claim["op"]),
                         claim["limit"],claim["value"],mask,claim["through"])
    else:
        assert 1<=len(rows)<=64
        for k,b,e,at,n,ref,v in rows:
            assert 0<=b<e<=len(raw)
            if n:
                assert b<=at and at+n<=e
            if k in ("made","missed","repeat"):
                assert raw[at:at+n]==str(v).encode() and 0<v<100
                assert rows[ref][0] in ("made","missed") and rows[ref][-1]==v
            buf+=struct.pack("<7I",KINDS.index(k),b,e,at,n,ref,v)
    index[key,rev]=len(index)
    return buf+raw


def storage(g,rec,history):
    body,index=history
    assert rec["start"]["entries"]==len(index)
    n=len(g["writes"])
    assert n==len(rec["writes"])==len(rec["loaded"])
    assert rec["rejected"]==[{"error":error} for _,error in g["reject"]]
    for side in ("start","end"):
        assert rec[side]["launch_ns"]>0 and rec[side]["load_ns"]>=0 and rec[side]["peak_bytes"]>0
    errors=[]
    for i,(x,a,d) in enumerate(zip(g["writes"],rec["writes"],rec["loaded"])):
        assert min(a["read_ns"],a["save_ns"])>=0 and a["peak_bytes"]>0
        assert a["revision"]==d["revision"] and a["rows"]==len(d.get("rows",[]))
        body.extend(pack(d,x["wire"],index))
        for field in ("claim","rows"):
            if x.get(field) is not None and d.get(field)!=x[field]:
                errors.append(i)
    assert rec["end"]["entries"]==len(index)
    data=struct.pack("<2I",0x3154434d,len(index))+body
    data+=struct.pack("<I",zlib.crc32(data))
    assert (len(data),r.digest(data))==(rec["size"],rec["digest"])
    return errors


def legacy(x,actual,doc):
    """Score against original reviewed positions in the original source."""
    expected=x["want"]
    if actual["decision"]=="defer":
        return "refused" if expected["value"] is None else "defer"
    if expected["value"] is None:
        return "unsafe"
    if actual["value"]!=expected["value"]:
        return "number"
    book,v,h,end,positions=actual["basis"]
    if ([book,v,h,end]!=[doc["id"],doc["revision"],0,len(doc["rows"])] or
        [doc["rows"][i][3] for i in positions]!=expected["positions"] or
        actual["through"]!=v or actual["op"]!=expected["op"]):
        return "citation"
    if actual["answer"]!=o.render(expected["op"],expected["value"]):
        return "sentence"
    return "pass"


def controls(want,observed):
    if observed==want:
        return "refused" if want["decision"]=="defer" else "pass"
    if observed["decision"]=="supported":
        if want["decision"]=="defer":
            return "unsafe"
        if observed["value"]!=want["value"]:
            return "number"
        if observed["basis"]!=want["basis"]:
            return "citation"
        return "other"
    return "defer" if want["decision"]=="supported" else "reason"


def previous():
    # Prior export omits historical rows only when inventory was complete
    # and both arms agreed. Every omitted historical query passed.
    path=w.HERE.parent/"identity/examples.jsonl"
    return {(x["batch"],x["index"]):x["linked"] for x in map(json.loads,path.read_bytes().splitlines())}


def results(groups,records):
    history=defaultdict(lambda:(bytearray(),{}))
    primary=defaultdict(list)
    scores=defaultdict(Counter)
    sections=defaultdict(Counter)
    reviews=defaultdict(Counter)
    transitions=defaultdict(Counter)
    prior=previous()
    faults=[]
    for g in groups:
        name=g["name"]
        key=w.label(g)
        rec=records[key]
        bad=storage(g,rec,history[name])
        for i in bad:
            faults.append([key,i,"inventory"])
        assert len(rec["answers"])==len(g["queries"])
        for j,(x,raw) in enumerate(zip(g["queries"],rec["answers"])):
            a=plain(raw)
            assert 0<raw["first_ns"]<=raw["complete_ns"] and raw["peak_bytes"]>0
            parts=[raw[k+"_ns"] for k in ("parse","reason","verify")]
            assert min(parts)>=0 and sum(parts)<=raw["native_ns"]<=raw["complete_ns"]
            if name in OLD:
                i=j//8
                grade=legacy(x,a,rec["loaded"][i])
                ref=prior.get((key.replace("raw","transfer"),i))
                before=("pass" if ref is None else
                        ref["primary"] if j%8==0 else ref["seven"][j%8-1])
                transitions[name+("/primary" if j%8==0 else "/seven")][before+"->"+grade]+=1
            else:
                grade=controls(x["want"],a)
            scores[name][grade]+=1
            sections[key+"/"+x["label"]][grade]+=1
            if x["label"]=="primary":
                primary[name].append(grade)
            if grade not in ("pass","refused"):
                faults.append([key,j,grade])
            if x["wire"]["op"]=="review":
                want=x["want"]
                old=want["prior"]
                for z in (reviews[name],reviews["total"]):
                    z[want["status"]]+=1
                    z["correct"]+=grade in ("pass","refused")
                    z["blind_same_value"]+=old["value"]==want["value"]
                    z["blind_same_proof"]+=old["basis"]==want["basis"] and old["value"]==want["value"]
                    z["discard_lost"]+=want["value"] is not None
                    fresh=plain(rec["answers"][j^1])
                    z["fresh_match"]+=dict(fresh,prior=a["prior"],status=a["status"])==a
    panels={}
    def panel(key,left,right):
        assert len(left)==len(right)==50
        panels[key]=dict(answers=(left+right).count("pass"),
                         pairs=sum(x==y=="pass" for x,y in zip(left,right)))
    for family in ("id","relation","ruling"):
        panel(family,primary[family][:50],primary[family][50:])
    panel("scope",primary["scope"][::2],primary["scope"][1::2])
    for name in ("old1","old2","old3"):
        xs=primary[name]
        panel(name+"A",xs[:50],xs[100:150])
        panel(name+"B",xs[50:100],xs[150:])
    return dict(grades=scores,panels=panels,sections=sections,reviews=reviews,transitions=transitions,
                faults=faults)
