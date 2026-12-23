"""Frozen grader: independent support, reconstruction and information tests."""
from collections import Counter
from pathlib import Path
import struct
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parent))
import cases as c

r, p = c.r, c.p
h = c.rerun.audit.h
s, v = h.s, h.v


def pack(request, doc, write):
    """Rebuild one full record from the source bytes, including second spans."""
    assert request["id"] == doc["id"] and doc["relation"] == "field_goal_yards"
    assert int(request["base"])+1 == doc["revision"] == write["revision"]
    assert doc["incomplete"] == write["incomplete"] in (0,1)
    assert write["facts"] == len(doc["facts"]) <= 64
    raw = request["text"].encode()
    assert r.digest(raw) == doc["source"]
    b = struct.pack("<48s5I",doc["id"].encode(),1,doc["revision"],len(raw),
                    write["facts"],doc["incomplete"])
    used = set()
    prev = -1
    for status,n,start,end,i,j,size in doc["facts"]:
        assert status in ("made","missed") and 1<=n<=99
        digits = str(n).encode()
        assert prev<i and 0<=start<=i<i+len(digits)<=end<=len(raw)
        assert (not j and not size) or (i<j and size==len(digits))
        for k in ([i,j] if j else [i]):
            assert k not in used and raw[k:k+len(digits)] == digits
            assert not raw[max(0,k-1):k].isdigit() and not raw[k+len(digits):k+len(digits)+1].isdigit()
            used.add(k)
        prev = i
        b += struct.pack("<7I",status=="missed",n,start,end,i,j,size)
    return b+raw


def interpretation(tool, rec, batch, body):
    """Check all storage, request, response and timing invariants before scoring."""
    name,base,rows = batch
    docs,queries = c.requests(*batch)
    n = len(docs)
    assert rec["start"]["revisions"] == n*base and rec["end"]["revisions"] == n*(base+1)
    assert len(rec["loaded"]) == len(rec["writes"]) == n
    assert len(rec["launch"]) == 2 and min(rec["launch"])>0
    assert all(rec[k]["load_ns"]>=0 and rec[k]["peak_bytes"]>0 for k in ("start","end"))
    store = {}
    for obj,d,w in zip(docs,rec["loaded"],rec["writes"]):
        assert w["read_ns"]>=0 and w["save_ns"]>=0
        if tool=="semantic3":
            assert all(not f[5] and not f[6] for f in d["facts"])
        body.extend(pack(obj,d,w))
        store[d["id"]] = d
    magic = 0x334d534d if tool=="semantic3" else 0x344d534d
    data = struct.pack("<II",magic,n*(base+1))+body
    data += struct.pack("<I",zlib.crc32(data))
    assert (len(data),r.digest(data)) == (rec["size"],rec["digest"])
    assert set(queries)==set(rec["replies"])
    for kind,requests in queries.items():
        answers = rec["replies"][kind]
        assert len(answers)==len(requests)
        for i,(obj,x) in enumerate(zip(requests,answers)):
            assert x["op"] == (p.OPS[i%7] if kind=="seven" else rows[i]["op"])
            assert x["peak_bytes"]>0
            if kind=="sentence":
                ref = rec["replies"]["primary"][i]
                expected = p.DEFER
                if ref["decision"]=="supported":
                    val = ref["answer"]
                    if ref["op"]=="count":
                        expected = val+(" field goal was made." if val=="1" else " field goals were made.")
                    else:
                        adj = {"max":"longest","min":"shortest"}[ref["op"]]
                        expected = f"The {adj} field goal was {val} yards."
                assert s.clean([x]) == s.clean([dict(ref,answer=expected)])
                x = dict(x,answer=ref["answer"])
            s.check_result(obj,x,store)
    return c.rerun.observation(rec)


def decision(row, doc, events, op):
    if not events:
        return "refused" if row["decision"]=="defer" else "unsafe"
    if row["decision"]=="defer":
        return "defer"
    if v.correct_answer(row,doc,events,op):
        return "pass"
    return "citation" if row["answer"]==str(v.value(events,op)) else "number"


def evaluate(batch,rec):
    group,base,rows = batch
    for i,(row,doc,reply) in enumerate(zip(rows,rec["loaded"],rec["replies"]["primary"])):
        events = row["events"]
        inv = bool(events) and v.correct_inventory(doc,events)
        links = [(f[4],f[5]) for f in doc["facts"] if f[6]]
        seven = rec["replies"]["seven"][i*7:i*7+7]
        result = [decision(x,doc,events,op) for x,op in zip(seven,p.OPS)]
        primary = decision(reply,doc,events,row["op"])
        assert primary == result[p.OPS.index(row["op"])]
        yield dict(key=row["key"], inventory=inv, linked=inv and links==row["witnesses"],
                   primary=primary, seven=result, facts=doc["facts"], incomplete=doc["incomplete"],
                   answer=reply["answer"], numbers=[x["answer"] for x in seven],
                   positions=[[doc["facts"][j][4] for _,_,ii in x["sources"] for j in ii] for x in seven])


def total(rows):
    return dict(reports=len(rows), inventory=sum(x["inventory"] for x in rows),
                linked=sum(x["linked"] for x in rows),
                all_pass=sum(set(x["seven"])=={"pass"} for x in rows),
                primary=Counter(x["primary"] for x in rows),
                seven=Counter(k for x in rows for k in x["seven"]))


def pairs(left,right):
    assert len(left)==len(right)
    return sum(a["primary"]==b["primary"]=="pass" for a,b in zip(left,right))


def loss(left,right,ledger):
    """Withholdings relative to the exact same archived model requests."""
    rows = [x for pair in zip(left,right) for x in pair]
    assert len(ledger)==len(rows)==100
    z = Counter()
    for x,old in zip(rows,ledger):
        assert old["report"]==x["key"]
        target = v.value(old["events"],old["op"])
        if x["primary"]!="pass":
            z["prior_reader"] += old["readers"][-1]["supported"]
            for dev,reply in zip(("host","phone"),old["drafts"]):
                z[dev+"_exact"] += reply==str(target)
                z[dev+"_prose"] += h.prose(reply,old["op"],target)
    return z


def compare(groups,records,ledger):
    results,by_group = {},{}
    bodies = {}
    for batch in groups:
        name,step,rows = batch
        key = f"{name}-{step}"
        rec = records[key]
        digest = interpretation(rec["tool"],rec,batch,bodies.setdefault(name,bytearray()))
        grades = list(evaluate(batch,rec))
        results[key] = dict(digest=digest, grades=grades)
        by_group[name,step] = grades
    stats = {}
    for j in range(3):
        a,b = (by_group[f"old{j+1}",i] for i in (0,1))
        for panel,k in (("A",0),("B",50)):
            x,y = a[k:k+50],b[k:k+50]
            prior = ledger[200*j+2*k:200*j+2*k+100]
            if records["old1-0"]["tool"]=="semantic3":
                for old,z in zip(prior,[v for pair in zip(x,y) for v in pair]):
                    ref = old["readers"][-1]
                    assert z["answer"]==ref["answer"] and z["incomplete"]==ref["incomplete"]
                    assert (z["primary"]=="pass")==ref["supported"]
                    assert [[f[4],f[1] if f[0]=="made" else -f[1]] for f in z["facts"]]==ref["observed"]
                    assert z["positions"][p.OPS.index(old["op"])]==ref["citations"]
            stats[f"old{j+1}{panel}"] = dict(total(x+y),pairs=pairs(x,y),lost=loss(x,y,prior))
    for family in ("id","relation","ruling","table"):
        a,b = (by_group[("table",i) if family=="table" else (family+str(i),0)] for i in (0,1))
        assert len(a)==len(b)==50
        z = stats[family] = dict(total(a+b),pairs=pairs(a,b))
        z["same_facts"] = sum(x["facts"]==y["facts"] and x["incomplete"]==y["incomplete"]
                              for x,y in zip(a,b))
        z["same_replies"] = sum(x["numbers"]==y["numbers"] and x["positions"]==y["positions"]
                                for x,y in zip(a,b))
        if family!="table":
            sides = [group[2] for group in groups if group[0] in (family+"0",family+"1")]
            assert len(sides)==2
            for i,(x,y) in enumerate(zip(*sides)):
                assert x["key"]==y["key"] and x["question"]==y["question"]
                assert v.value(x["events"],"count")!=v.value(y["events"],"count")
                assert v.value(x["events"],"sum")!=v.value(y["events"],"sum")
            counts = Counter()
            for row,reading in zip(sides[0]+sides[1],a+b):
                ys = [f[1] for f in reading["facts"] if f[0]=="made"]
                expected = v.value(row["events"],"count")
                counts["mentions"] += len(ys)==expected
                counts["unique_values"] += len(set(ys))==expected
            z["counts_from_facts"] = counts
    for name in ("rewrites","ambiguous","transfer"):
        stats[name] = total(by_group[name,0])
    for step in (0,1,2):
        stats[f"correction{step}"] = total(by_group["correction",step])
    transfer, = [rows for name,_,rows in groups if name=="transfer"]
    for group in ("paired","plain","partial","scope"):
        stats[group] = total([z for x,z in zip(transfer,by_group["transfer",0]) if x["group"]==group])
    return results,stats
