"""Verify the second experiment and report label and source results separately."""
from collections import Counter
from pathlib import Path
from statistics import median
import struct
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import replicate as c

r,p,v,trial,OUT = c.r,c.p,c.v,c.trial,c.OUT
s = v.s


def pack(obj,d,w):
    raw = obj["text"].encode()
    assert r.digest(raw)==d["source"] and obj["id"]==d["id"]
    assert d["revision"]==w["revision"]==int(obj["base"])+1
    assert d["incomplete"]==w["incomplete"] in (0,1)
    assert len(d["facts"])==w["facts"]<=64
    if obj["op"]=="fees":
        return s.pack(obj,d,w)
    assert d["relation"]=="field_goal_yards"
    b = struct.pack("<48s5I",d["id"].encode(),1,d["revision"],len(raw),w["facts"],w["incomplete"])
    prev = -1
    for status,n,a,end,i,x,y in d["facts"]:
        assert not x and not y and status in ("made","missed")
        digits = str(n).encode()
        assert prev<i and 0<=a<=i<i+len(digits)<=end<=len(raw)
        assert raw[i:i+len(digits)]==digits and not raw[i+len(digits):i+len(digits)+1].isdigit()
        assert not raw[max(0,i-1):i].isdigit()
        prev = i
        b += struct.pack("<7I",status=="missed",n,a,end,i,x,y)
    return b+raw


def memory(sessions,dev):
    archive,current = {},{}
    body,n = b"",0
    reads,replies = [],[]
    for key,docs,questions in sessions:
        result = r.load(OUT/dev/(key+".json"))
        s.health(result["state"],dev)
        assert result["start"]["revisions"]==n and result["end"]["revisions"]==n+len(docs)
        assert len(docs)==len(result["writes"])==len(result["loaded"])
        for obj,d,w in zip(docs,result["loaded"],result["writes"]):
            assert int(obj["base"])==current.get(obj["id"],{}).get("revision",0)
            body += pack(obj,d,w)
            current[obj["id"]] = d
        n += len(docs)
        data = struct.pack("<II",0x324d534d,n)+body
        data += struct.pack("<I",zlib.crc32(data))
        assert (r.digest(data),len(data))==(result["digest"],result["size"])
        assert set(result["replies"])==set(questions)
        if "primary" in questions:
            reads.extend(result["writes"])
            print(dev,key,"size, load ns",len(data),result["end"]["load_ns"])
        for g,qs in questions.items():
            rows = result["replies"][g]
            assert len(rows)==len(qs)
            for obj,x in zip(qs,rows):
                s.check_result(obj,x,current)
            if g=="primary":
                replies.extend(rows)
            if g=="fee":
                expected = list(p.fees())[int(key[-1])][-1]
                assert [x["answer"] for x in rows]==expected
                assert s.clean(rows)==s.clean(r.load(r.OUT/dev/(key+".json"))["replies"][g])
        archive[key] = (current.copy(),{k:s.clean(rs) for k,rs in result["replies"].items()},result["digest"])
    if replies:
        print(dev,"medians ns read, publish",median(x["read_ns"] for x in reads),
              median(x["save_ns"] for x in reads))
        s.timing(dev+" store",replies)
    return archive


def summary(rows,fresh,model):
    for start in (0,50):
        z,fail,off = Counter(),[],[]
        for i in range(start,start+50):
            k,qa,op,variants = rows[i]
            pair = []
            for side,name in enumerate(("base","winner")):
                text,events = variants[side]
                target = str(v.value(events,op))
                docs,results,_ = fresh[name]
                doc = docs["r"+str(i)]
                assert r.digest(text)==doc["source"]
                x = results["primary"][i]
                ok = v.correct_answer(x,doc,events,op)
                natural = model[2*i+side]["answer"]
                pair.append((ok,natural==target))
                inv = v.correct_inventory(doc,events)
                z["exact_inventory"] += inv
                z["operator"] += x["op"]==op
                z["supported_correct"] += ok
                z[name] += ok
                z["model"] += natural==target
                z["lost"] += natural==target and not ok
                z["unsupported"] += x["decision"]!="defer" and not ok
                z["defer"] += x["decision"]=="defer"
                if not ok or not inv:
                    fail.append((i,name,k,target,x["answer"],inv))
                if not side:
                    first,external = s.labels(qa,0)
                    z["label"] += x["answer"] in external
                    z["model_label"] += natural in external
                    z["source_label"] += target in external
                    if target not in external:
                        off.append((i,k,target,first,sorted(external)))
                for j,op2 in enumerate(p.OPS):
                    a = results["extra"][7*i+j]
                    z["extra_operator"] += a["op"]==op2
                    z["extra_correct" if v.correct_answer(a,doc,events,op2) else
                      "extra_defer" if a["decision"]=="defer" else "extra_wrong"] += 1
            z["pairs"] += all(x[0] for x in pair)
            z["model_pairs"] += all(x[1] for x in pair)
        print("panel",start//50,dict(z))
        print("reader/inventory",fail)
        print("label conflicts",off)


def observations(rows,dev,vocab):
    prev = s.p,s.OUT
    try:
        s.p,s.OUT = trial.p,OUT
        return s.drafts(rows,dev,vocab)
    finally:
        s.p,s.OUT = prev


def check(path):
    old,rows = c.cases(path)
    meta = r.load(OUT/"freeze.json")
    assert all(meta[k]==val for k,val in c.config(old,rows).items())
    impl = r.load(OUT/"implementation.json")
    assert all(r.sha(HERE/name)==digest for name,digest in impl["source"].items())
    assert trial.source()==r.load(r.OUT/"freeze.json")["source"]
    assert r.load(r.OUT/"records.lock")==trial.inventory()
    vocab = {}
    for line in (OUT/"pieces.txt").read_text().splitlines():
        i,end,b = line.split(" ")
        assert int(i) not in vocab and int(end)==(int(i) in (2,7))
        vocab[int(i)] = bytes.fromhex(b)
    seen,models,legacy,fresh = set(),{},{},{}
    with c.adapter():
        assert r.load(OUT/"records.lock")==trial.inventory()
        for dev in ("host","san","phone"):
            raw = (OUT/dev/"structured.txt").read_bytes().splitlines()
            assert [list(map(int,l.split())) for l in raw]==[p.answers(xs) for xs in c.lists(rows)]
            legacy[dev] = memory(p.sessions(old),dev)
            fresh[dev] = memory(c.phases(rows),dev)
            assert legacy[dev]==legacy["host"] and fresh[dev]==fresh["host"]
            models[dev],used = observations(rows,dev,vocab)
            seen.update(used)
            if dev=="san":
                continue
            prev = [r.load(r.OUT/dev/f"draft-{i}.json") for i in range(200)]
            s.counts(old,legacy[dev],prev)
            v.audit_first(old,legacy[dev],prev)
            summary(rows,fresh[dev],models[dev])
            s.timing(dev+" model",list(models[dev].values()))
    assert seen==set(vocab)
    for i,x in models["san"].items():
        assert s.clean([x])==s.clean([models["host"][i]])
    assert all(models["phone"][i]["prompt"]==models["host"][i]["prompt"] for i in range(200))
    print("pieces",len(vocab),"sample differences",
          [i for i in range(200) if models["phone"][i]["tokens"]!=models["host"][i]["tokens"]])
    visits = list(OUT.glob("visit-*"))
    assert visits
    for visit in visits:
        setup,cleanup = [r.load(visit/(name+".json")) for name in ("setup","cleanup")]
        assert setup["freeze"]==r.sha(OUT/"freeze.json") and cleanup["absent"]
        assert cleanup["before"]["identity"]==["2000","devonn","34"]
        assert all(cleanup["before"][k]==cleanup["after"][k] for k in ("identity","config","names","links"))
        for k in trial.TOOLS+trial.LIBS+[trial.GEN]:
            identity = k if k==trial.GEN else "android/bin/"+("semantic2" if k=="semantic" else k)
            assert impl["build"][identity]==setup["staged"][k]==cleanup["removed"][k]
        if "legacy.db" in cleanup["removed"]:
            assert cleanup["removed"]["legacy.db"]==legacy["phone"]["fee4"][2]
            assert cleanup["removed"]["memory.db"]==fresh["phone"]["winner"][2]
    return old,rows,models,legacy,fresh


if __name__=="__main__":
    assert __debug__
    check(Path(sys.argv[1]))
