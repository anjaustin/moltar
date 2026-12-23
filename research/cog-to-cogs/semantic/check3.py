"""Verify the entire third collection and score both new panels."""
from collections import Counter
from pathlib import Path
import re
from statistics import median
import struct
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run3 as u

r,p,c,v,trial,OUT = u.r,u.p,u.c,u.v,u.trial,u.OUT
s = v.s


def prose(answer,op,target):
    extreme = "longest" if op=="max" else "shortest"
    sentence = rf"The {extreme} field goal(?: in the game| of the game| in the match)? was {target} yards\."
    return bool(re.fullmatch(rf"{target}(?: yards)?|{sentence}",answer.strip()))


def memory(dev,sessions):
    history,active={},{}
    n=0
    body=bytearray()
    for name,writes,questions in sessions:
        rec=r.load(OUT/dev/(name+".json"))
        s.health(rec["state"],dev)
        assert rec["start"]["revisions"]==n and rec["end"]["revisions"]==n+len(writes)
        assert len(writes)==len(rec["writes"])==len(rec["loaded"])
        for obj,w,d in zip(writes,rec["writes"],rec["loaded"]):
            assert int(obj["base"])==active.get(obj["id"],{}).get("revision",0)
            assert w["read_ns"]>=0 and w["save_ns"]>=0
            body.extend(u.a.results.pack(obj,d,w))
            active[obj["id"]]=d
        n+=len(writes)
        raw=struct.pack("<II",0x334d534d,n)+body
        raw+=struct.pack("<I",zlib.crc32(raw))
        assert (len(raw),r.digest(raw))==(rec["size"],rec["digest"])
        assert set(rec["replies"])==set(questions)
        replies={}
        for key,requests in questions.items():
            answers=rec["replies"][key]
            assert len(requests)==len(answers)
            for i,(req,x) in enumerate(zip(requests,answers)):
                if key=="sentence":
                    ref=rec["replies"]["primary"][i]
                    assert req==dict(questions["primary"][i],op="explain")
                    adj="shortest" if ref["op"]=="min" else "longest"
                    expected=(p.DEFER if ref["decision"]=="defer" else
                              f"The {adj} field goal was {ref['answer']} yards.")
                    assert s.clean([x])==s.clean([dict(ref,answer=expected)])
                    x=dict(x,answer=ref["answer"])
                s.check_result(req,x,active)
            replies[key]=s.clean(answers)
            if key=="fee":
                assert replies[key]==s.clean(r.load(r.OUT/dev/(name+".json"))["replies"][key])
        history[name]=(active.copy(),replies,rec["digest"])
    return history


def controls(history):
    docs,replies,_=history["controls"]
    for j in range(len(u.controls.BLOCK)):
        assert docs[str(j)]["incomplete"] and all(
            x["decision"]=="defer" for x in replies["checks"][j*7:j*7+7])
    for i,(text,values) in enumerate(u.controls.EVENTS,len(u.controls.BLOCK)):
        d=docs[str(i)]
        assert d["source"]==r.digest(text) and not d["incomplete"]
        assert [f[1] if f[0]=="made" else -f[1] for f in d["facts"]]==values
        assert [x["answer"] for x in replies["checks"][i*7:i*7+7]]==[
            p.DEFER if n<0 else str(n) for n in p.answers(values)]
    for i,want in enumerate(("56","44",p.DEFER,"56")):
        docs,answers,_=history["eligibility"+str(i)]
        assert docs["eligibility"]["revision"]==i+1
        assert answers["primary"][0]["answer"]==want


def score(rows,fresh,model):
    u.a.results.summary(rows,fresh,model)
    for start in (0,50):
        z=Counter()
        for j in range(start,start+50):
            key,qa,op,versions=rows[j]
            pair=[]
            for side,(name,(text,events)) in enumerate(zip(("base","winner"),versions)):
                target=str(v.value(events,op))
                doc=fresh[name][0][f"r{j}"]
                row=fresh[name][1]["primary"][j]
                answer=model[2*j+side]["answer"]
                ok=v.correct_answer(row,doc,events,op)
                success=prose(answer,op,target)
                z["prose"]+=success
                z["lost_prose"]+=success and not ok
                z["numeric_only"]+=row["answer"]==target
                z["fully_verified"]+=ok and v.correct_inventory(doc,events)
                pair.append(success)
                if j==50:
                    without=events[:4]+events[5:]
                    print("ambiguous",key,name,target,"without disputed play",v.value(without,op),
                          "answer",row["answer"])
            z["prose_pairs"]+=all(pair)
        print("secondary",start//50,dict(z))


def drafts(dev,rows,vocab):
    old=s.OUT,s.p
    try:
        s.OUT,s.p=OUT,trial.p
        return s.drafts(rows,dev,vocab)
    finally:
        s.OUT,s.p=old


def verify(groups):
    frozen=r.load(OUT/"freeze.json")
    assert all(frozen[k]==val for k,val in u.spec(groups).items())
    impl=r.load(OUT/"implementation.json")
    assert all(r.sha(HERE/k)==h for k,h in impl["source"].items())
    assert r.sha(c.OUT/"records.lock")==u.a.SECOND
    with c.adapter():
        assert r.load(c.OUT/"records.lock")==trial.inventory()
    assert r.load(r.OUT/"records.lock")==trial.inventory()
    vocab={}
    for line in (OUT/"pieces.txt").read_text().splitlines():
        i,end,token=line.split(" ")
        assert int(i) not in vocab and int(end)==(int(i) in (2,7))
        vocab[int(i)]=bytes.fromhex(token)
    history,model,seen={},{},set()
    rows=groups[2]
    with u.adapter():
        assert r.load(OUT/"records.lock")==trial.inventory()
        for dev in ("host","san","phone"):
            xs=(OUT/dev/"structured.txt").read_bytes().splitlines()
            assert [list(map(int,x.split())) for x in xs]==[p.answers(vs) for vs in c.lists(rows)]
            history[dev]={db:memory(dev,sessions) for db,sessions in u.batches(*groups)}
            assert history[dev]==history["host"]
            controls(history[dev]["controls"])
            starts=r.load(OUT/dev/"starts.json")
            assert [tool for tool,t in starts if t>0]==["semantic"]*34+["semantic-model"]
            print(dev,"launch medians ns store, model",median(t for _,t in starts[:-1]),starts[-1][1])
            model[dev],ids=drafts(dev,rows,vocab)
            seen.update(ids)
            if dev!="san":
                score(rows,history[dev]["fresh"],model[dev])
                s.timing(dev+" model",list(model[dev].values()))
                for key in ("primary","sentence"):
                    s.timing(dev+" "+key,[q for name in ("base","winner")
                             for q in r.load(OUT/dev/(name+".json"))["replies"][key]])
    assert seen==set(vocab)
    for i,row in model["san"].items():
        assert s.clean([row])==s.clean([model["host"][i]])
    assert all(model["host"][i]["prompt"]==model["phone"][i]["prompt"] for i in range(200))
    print("pieces",len(vocab),"token differences",
          [i for i in range(200) if model["host"][i]["tokens"]!=model["phone"][i]["tokens"]])
    visits=list(OUT.glob("visit-*"))
    assert visits
    for visit in visits:
        setup,cleanup=[r.load(visit/(name+".json")) for name in ("setup","cleanup")]
        assert setup["freeze"]==r.sha(OUT/"freeze.json") and cleanup["absent"]
        assert cleanup["before"]["identity"]==["2000","devonn","34"]
        assert all(cleanup["before"][k]==cleanup["after"][k] for k in ("identity","config","names","links"))
        assert not cleanup["after"]["links"]
        for name in trial.TOOLS+trial.LIBS+[trial.GEN]:
            key=name if name==trial.GEN else "android/bin/"+name
            assert impl["build"][key]==setup["staged"][name]==cleanup["removed"][name]
        for db,phases in history["phone"].items():
            assert cleanup["removed"][db+".db"]==phases[next(reversed(phases))][2]
    return history,model


if __name__=="__main__":
    assert __debug__
    verify(u.data(Path(sys.argv[1])))
