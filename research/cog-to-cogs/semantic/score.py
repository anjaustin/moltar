"""Read sealed observations, rebuild snapshots and independently rescore answers."""
from collections import Counter
from pathlib import Path
import re
from statistics import median
import struct
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import trial

p, r, OUT = trial.p, trial.r, trial.OUT
STATES = ["made","missed","current","expired","unapproved"]


def labels(qa,shift):
    def numeric(a):
        v = a["number"] or (a["spans"][0] if len(a["spans"])==1 else "")
        match = re.fullmatch(r"([0-9]+)(?:[- ]yards?)?",v.strip(),re.I)
        return str(int(match[1])+shift) if match else None
    answers = [numeric(a) for a in [qa["answer"],*qa.get("validated_answers",[])]]
    return answers[0],set(answers)-{None}


def prompt(obj):
    return ("<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. "
            "Answer based on the provided reference information when available. "
            "If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n"
            "<|im_start|>user\nContext:\n"+obj["passage"]+"\n\nQuestion: "+obj["question"]+
            "\nGive only the number of yards in digits, or UNKNOWN if the report does not say."
            "<|im_end|>\n<|im_start|>assistant\n").encode()


def health(value,dev):
    if dev=="phone":
        assert value["Thermal Status"]=="0" and value["BatteryLevelLow"]=="false"
    else:
        assert value is None


def drafts(data,dev,table):
    group = list(p.model(data))
    seen = set()
    rows = {}
    for i in (trial.CONTROL if dev=="san" else range(200)):
        x = r.load(OUT/dev/f"draft-{i}.json")
        assert x["i"]==i and x["prompt"][0]==1 and x["eog"] in (2,7)
        health(x["state"],dev)
        assert not set(x["tokens"]) & {2,7}
        assert b"".join(table[j] for j in x["prompt"][1:])==prompt(group[i])
        assert b"".join(table[j] for j in x["tokens"])==x["answer"].encode()
        assert (x["first_ns"] is not None)==bool(x["answer"])
        assert 0<=x["writes_ns"]<=x["native_ns"]<=x["complete_ns"]
        seen.update(x["prompt"]+x["tokens"]+[x["eog"]])
        rows[i] = x
    return rows,seen


def timing(key,rows):
    fields = ("first_ns","complete_ns","native_ns")
    stats = {k:median(x[k] for x in rows if x[k] is not None) for k in fields}
    stats["residual_ns"] = median(x["complete_ns"]-x["native_ns"]+x.get("writes_ns",0) for x in rows)
    if "parse_ns" in rows[0]:
        stats.update({k:median(x[k] for x in rows) for k in ("parse_ns","reason_ns")})
    print(key,"medians",stats,"peak_bytes",max(x["peak_bytes"] for x in rows))


def pack(obj,seen,w):
    raw = obj["text"].encode()
    assert seen["source"]==r.digest(raw) and obj["id"]==seen["id"]
    assert (seen["revision"],seen["incomplete"],len(seen["facts"]))==(
        w["revision"],w["incomplete"],w["facts"])
    fee = obj["op"]=="fees"
    assert seen["relation"]==("monthly_fee_usd" if fee else "field_goal_yards")
    assert w["revision"]==int(obj["base"])+1 and 0<=w["facts"]<=64
    record = struct.pack("<48s5I",obj["id"].encode(),1+fee,w["revision"],len(raw),w["facts"],w["incomplete"])
    previous = -1
    for status,val,a,b,num,name,n in seen["facts"]:
        assert previous < num and 0<=a<=num<b<=len(raw)
        previous = num
        assert raw[num:b].startswith(str(val).encode())
        if fee:
            assert raw[name:name+n].isalpha() and status in STATES[2:] and raw[num-1:num]==b"$"
        else:
            assert not name and not n and status in STATES[:2]
            assert re.match(rb"[0-9]+[- ]yard",raw[num:b],re.I)
        record += struct.pack("<7I",STATES.index(status),val,a,b,num,name,n)
    return record+raw


def check_result(obj,x,store):
    assert 0<x["first_ns"]<=x["complete_ns"]
    assert 0<=x["parse_ns"]+x["reason_ns"]<=x["native_ns"]<=x["complete_ns"]
    for key,rev,indices in x["sources"]:
        d = store[key]
        assert rev==d["revision"] and not d["incomplete"]
        assert sorted(set(indices))==indices and all(0<=i<len(d["facts"]) for i in indices)
    if x["decision"]=="defer":
        assert x["answer"]==p.DEFER and not x["sources"]
    if obj["id"]=="*":
        return
    assert x["subject"]==obj["id"]
    if x["decision"]=="defer":
        return
    doc = store[obj["id"]]
    assert x["decision"]=="supported" and x["op"] in p.OPS
    facts = doc["facts"]
    v = p.answers([f[1] if f[0]=="made" else -f[1] for f in facts])[p.OPS.index(x["op"])]
    assert v>=0 and x["answer"]==str(v)
    idx = [k for k,f in enumerate(facts) if f[0]=="made"]
    if x["op"] in ("min","max"):
        idx = [k for k in idx if facts[k][1]==v]
    if x["op"]=="first":
        idx = idx[:1]
    if x["op"]=="last":
        idx = idx[-1:]
    assert x["sources"]==[[obj["id"],doc["revision"],idx]]


def clean(rows):
    return [{k:v for k,v in x.items() if not k.endswith(("_ns","_bytes"))} for x in rows]


def memory(data,dev):
    structured = (OUT/dev/"structured.txt").read_bytes().splitlines()
    assert [list(map(int,x.split())) for x in structured]==[p.answers(xs) for xs in p.inputs(data)]
    current = {}
    body = b""
    archive = {}
    reads,loads,queries = [],[],[]
    n = 0
    for key,docs,questions in p.sessions(data):
        result = r.load(OUT/dev/(key+".json"))
        health(result["state"],dev)
        assert result["start"]["revisions"]==n and result["end"]["revisions"]==n+len(docs)
        assert len(docs)==len(result["writes"])==len(result["loaded"])
        assert set(questions)==set(result["replies"])
        for obj,loaded,w in zip(docs,result["loaded"],result["writes"]):
            assert int(obj["base"])==current.get(obj["id"],{}).get("revision",0)
            body += pack(obj,loaded,w)
            current[obj["id"]] = loaded
        n += len(docs)
        data_bytes = struct.pack("<II",0x314d534d,n)+body
        data_bytes += struct.pack("<I",zlib.crc32(data_bytes))
        assert len(data_bytes)==result["size"] and r.digest(data_bytes)==result["digest"]
        if not key.startswith("fee"):
            reads.extend(result["writes"])
            loads.append(result["end"]["load_ns"])
        replies = {}
        for group,qs in questions.items():
            rows = result["replies"][group]
            assert len(rows)==len(qs)
            for obj,x in zip(qs,rows):
                check_result(obj,x,current)
            replies[group] = clean(rows)
            if group in ("train","dev"):
                queries.extend(rows)
            if group=="fee":
                expected = list(p.fees())[int(key[-1])][-1]
                assert [x["answer"] for x in rows]==expected
                decisions = {p.DEFER:"defer",p.UNKNOWN:"unknown",p.CONFLICT:"conflict"}
                assert [x["decision"] for x in rows]==[decisions.get(a,"supported") for a in expected]
        archive[key] = (current.copy(),replies,result["digest"])
    print(dev,n,"revisions",len(current),"IDs",len(data_bytes),"bytes",len(structured)*7,"calculations")
    print("read, publish medians ns",median(x["read_ns"] for x in reads),
          median(x["save_ns"] for x in reads),"reload ns",loads)
    timing("store",queries)
    return archive


def counts(data,archive,model):
    for group,start in (("train",0),("dev",100)):
        z,fail = Counter(),[]
        for j,(key,source,qa) in enumerate(data[group]):
            wins = {"reader":[], "model":[]}
            for shift,variant in enumerate(("original","shift")):
                i = start+2*j+shift
                first,all_targets = labels(qa,shift)
                docs,resp,_ = archive[variant]
                row = resp[group][j]
                text = r.change(source) if shift else source
                doc = docs[row["subject"]]
                assert doc["source"]==r.digest(text)
                z["operator"] += row["op"]==("min" if "shortest" in qa["question"].lower() else "max")
                z["literal_ledger"] += (not doc["incomplete"] and
                   [(f[4],f[1]) for f in doc["facts"] if f[0]=="made"]==r.mentions(text))
                z["multiple_targets"] += len(all_targets)>1
                z["no_number"] += not all_targets
                for method,out in (("reader",row["answer"]),("model",model[i]["answer"])):
                    success = out in all_targets
                    wins[method].append(success)
                    z[method+"_first"] += out==first
                    z[method+"_hit"] += success
                    z[method+"_"+variant] += success
                if not wins["reader"][-1]:
                    z[row["decision"]+"_miss"] += 1
                    fail.append((i,key,first,sorted(all_targets),row["answer"]))
                z["lost"] += wins["model"][-1] and not wins["reader"][-1]
                z["gained"] += wins["reader"][-1] and not wins["model"][-1]
            for method,pair in wins.items():
                z[method+"_pair"] += all(pair)
        print(group,dict(z),"all reader failures",fail)
    z = Counter()
    misses = []
    for (key,_,qa),x in zip(data["wide"],archive["original"][1]["wide"]):
        first,targets = labels(qa,0)
        z[x["decision"]] += 1
        z["operator"] += x["op"]!="unsupported"
        z["hit"] += x["answer"] in targets
        z["first"] += x["answer"]==first
        if x["decision"]!="defer" and x["answer"] not in targets:
            misses.append((key,qa["query_id"],x["answer"],sorted(targets)))
    print("wide",dict(z),"off-label",misses)
    for name in ("original","rotate"):
        z = Counter()
        docs,result,_ = archive[name]
        for j,source in enumerate(p.original(data)):
            text = source if name=="original" else r.change(source,True)
            rows = result["extra"][j*7:j*7+7]
            vals = p.answers([n for _,n in r.mentions(text)])
            assert [v["op"] for v in rows]==p.OPS
            assert all(docs[v["subject"]]["source"]==r.digest(text) for v in rows)
            for row,v in zip(rows,vals):
                z[row["decision"]] += 1
                z["literal_match"] += row["answer"]==str(v)
        print(name,"extra",dict(z))


def check(data):
    assert r.load(OUT/"records.lock")==trial.inventory()
    meta = r.load(OUT/"freeze.json")
    assert meta["source"]==trial.source() and meta["reserve"]==p.LOCK
    assert meta["model"]==[r.digest(r.encoded(x)) for x in p.model(data)]
    assert meta["structured"]==r.digest(p.signed(data))
    assert meta["sessions"]==[[k,r.digest(r.encoded([docs,qs]))] for k,docs,qs in p.sessions(data)]
    vocab = {}
    for line in (OUT/"pieces.txt").read_text().splitlines():
        i,end,piece = line.split(" ")
        assert int(i) not in vocab and int(end)==(int(i) in (2,7))
        vocab[int(i)] = bytes.fromhex(piece)
    union,results,mem = set(),{},{}
    for dev in ("host","san","phone"):
        mem[dev] = memory(data,dev)
        assert mem[dev]==mem["host"]
        results[dev],ids = drafts(data,dev,vocab)
        union.update(ids)
        if dev!="san":
            timing("model",results[dev].values())
            counts(data,mem[dev],results[dev])
    assert set(vocab)==union
    for k,row in results["san"].items():
        assert clean([row])==clean([results["host"][k]])
    for i in range(200):
        assert results["host"][i]["prompt"]==results["phone"][i]["prompt"]
    print("pieces",len(vocab),"draft differences",[i for i in range(200)
          if results["host"][i]["tokens"]!=results["phone"][i]["tokens"]])
    visits = list(OUT.glob("visit-*"))
    assert visits
    for visit in visits:
        setup,cleaned = [r.load(visit/f"{x}.json") for x in ("setup","cleanup")]
        assert setup["freeze"]==r.sha(OUT/"freeze.json") and cleaned["absent"]
        assert all(cleaned["before"][k]==cleaned["after"][k] for k in ("names","links","identity","config"))
        assert cleaned["before"]["identity"]==["2000","devonn","34"]
        assert setup["staged"]=={k:meta["build"][k if k==trial.GEN else "android/bin/"+k]
                                 for k in trial.TOOLS+trial.LIBS+[trial.GEN]}
        assert all(cleaned["removed"][k]==h for k,h in setup["staged"].items())
        if "memory.db" in cleaned["removed"]:
            assert cleaned["removed"]["memory.db"]==mem["phone"]["fee4"][2]
    return mem,results


if __name__=="__main__":
    assert __debug__
    check(p.panels(Path(sys.argv[1])))
