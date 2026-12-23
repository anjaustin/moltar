"""Single-head intervention with no reference times in the inference input."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import order
import fresh

t,s = order.t,fresh.s
OUT = t.RAW/"binding-redirect"
MENTIONS = t.RAW/"binding-mentions"


def panel():
    assert t.sha(MENTIONS/"records.lock")=="4cfd12f14262352bd9cc1237f8c52d14d38bb861432a389439eb541bccddb3c9"
    for name,h in t.load(MENTIONS/"records.lock").items():
        assert t.sha(MENTIONS/name)==h
    assert t.sha(t.RAW/"binding/freeze.json")=="8165744f2eacab31194e91ab2882ab98cac7d4e39e4d185ffa795a57d4e65b14"
    data = []
    def add(prompt,ids,vocab,other=0):
        text = b"".join(vocab[k] for k in prompt[1:]).decode()
        docs = text.split("Context:\n")[1].split("\n\nQuestion: ")[0].splitlines()
        a,u,b,v = re.fullmatch(r"On today's schedule ([A-Z]) leaves at (\d\d:\d\d) and ([A-Z]) at (\d\d:\d\d)\.",
                               next(d for d in docs if d.startswith("On "))).groups()
        tpos = 56 if docs[0].startswith("On ") else 71
        q = len(prompt)-18
        who = vocab[prompt[q]].decode().strip()
        assert who in (a,b) and f"What time does bus {who} leave?" in text
        assert t.decode(ids,vocab).startswith((who+" leaves ",f"Bus {who} leaves "))
        assert [vocab[prompt[j]].decode().strip() for j in (tpos,tpos+8)]==[a,b]
        r = [j for j in range(52,q) if j not in (tpos,tpos+8) and prompt[j] in (prompt[tpos],prompt[tpos+8])]
        assert len(r)==2*(len(docs)-1)
        data.append(dict(prompt=prompt,ids=ids,t=tpos,r=r or [-1,-1],q=q,bus=who,times=[u,v],
                         target={a:u,b:v}[who],pair=len(data)^other))
    v = t.vocab("echo.tsv")
    for x in t.load(t.RAW/"binding/freeze.json")["rows"]:
        add(x["prompt"],x["ids"],v,18)
    v = t.vocab("pieces.tsv")
    for x in t.fresh_cases(t.ledger("fresh.jsonl")):
        add(x["prompt"],x["out"][-1],v,1)
    v = t.vocab("focus.tsv")
    for x in order.ledger()[:400]:
        add(x[3],x[4],v)
        data[-1]["pair"] = 164+((len(data)-165)^4)
    assert len(data)==564
    for x in data:
        y = data[x["pair"]]
        assert [j for j,(a,b) in enumerate(zip(x["prompt"],y["prompt"])) if a!=b]==[x["t"],x["t"]+8]
        assert x["target"]!=y["target"]
    return data


def inputs():
    files = ("redirect.py","redirect.c","REDIRECT.md","read.c","study.py","order.py","clock_trace.py","fresh.py",
             "pieces.tsv","focus.tsv","echo.tsv","focus.jsonl","fresh.jsonl","../verification/pieces.py")
    return dict(source={k:t.sha(HERE/k) for k in files},rows=panel())


def payload(rows):
    return (str(len(rows))+"\n"+"".join(" ".join(map(str,[len(x["prompt"]),x["t"],*x["r"],x["q"],*x["prompt"]]))+"\n"
                                     for x in rows)).encode()


def score(rows):
    lines = (OUT/"redirect.jsonl").read_bytes().splitlines(keepends=True)
    assert (OUT/"redirect-san.jsonl").read_bytes()==b"".join(lines[:16])
    old = {i:z for i,f,m,ids,logits,z in map(json.loads,(MENTIONS/"mentions.jsonl").read_bytes().splitlines()) if not f and m<0}
    it = iter(map(json.loads,lines))
    data = {}
    for i,x in enumerate(rows):
        pos = x["t"]
        p = x["prompt"]
        choice = (5 if p[pos+4]!=p[pos+11] else 7)-(x["ids"][0]!=22531)
        for k in range(-1,7 if len(p)==113 else 5):
            a,b,j,ids,z,scores,text = next(it)
            assert (a,b)==(i,k) and ids[-1]==7 and 7 not in ids[:-1]
            assert ids[:choice-3 if choice in (4,5) else choice-5]==x["ids"][:choice-3 if choice in (4,5) else choice-5]
            assert (len(z)==4)==(ids[:choice]==x["ids"][:choice])
            if k<0:
                assert ids==x["ids"] and j==-1 and len(scores)==len(p)+1+(ids[0]==22531)
                if i<64:
                    assert scores==old[i]
                top = scores.index(max(scores))
                a,b = sorted([pos,pos+8],key=lambda j:-scores[j])
                route = sorted(x["r"],key=lambda j:p[j]!=p[x["q"]])
                positions = [-1,a,b,x["q"],top,*route]
            else:
                assert not scores and j==positions[k]
                if not k:
                    assert (ids,z,text)==data[i,-1][:3]
            data[i,k] = ids,z,text,fresh.grade(x,bytes.fromhex(text).decode()),positions
    assert not list(it)
    print(len(lines),t.sha(OUT/"records.lock"))
    for name,indices in [("original",range(64)),("fresh",range(64,164)),*(
            (m,range(164+j,564,4)) for j,m in enumerate(("first","second","after","alone")))]:
        print(name,"higher-scoring label matches question",sum(
            rows[i]["prompt"][data[i,-1][4][1]]==rows[i]["prompt"][rows[i]["q"]] for i in indices))
        for k in (-1,1,2,3,4,5,6):
            if (indices.start,k) not in data:
                continue
            counts = Counter()
            for i in indices:
                x = rows[i]
                ids,z,text,grade,_ = data[i,k]
                ok = grade=="correct"
                base = data[i,-1][3]=="correct"
                counts["correct"]+=ok
                counts["pairs"]+=ok and x["pair"]>i and data[x["pair"],k][3]=="correct"
                counts["fixed"]+=ok and not base
                counts["lost"]+=base and not ok
                counts["other"]+=grade=="other"
                counts["aligned"]+=bool(z)
                if z:
                    sign = 1 if x["times"][0]==x["target"] else -1
                    counts["numeral"]+=sign*(z[2]-z[3])>0
                    orig = data[i,-1][1]
                    counts["improved margin"]+=sign*((z[0]-z[1])-(orig[0]-orig[1]))>0
            print(k,dict(counts))


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    params = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        params["build"] = {**s.build(lab),**{k:t.sha(lab/k) for k in ("redirect","redirect-san")}}
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(params,utc=datetime.now(timezone.utc).isoformat()))
        print(t.sha(OUT/"freeze.json"),flush=True)
    else:
        meta = t.load(OUT/"freeze.json")
        assert all(v==meta[k] for k,v in params.items())
        if action=="run":
            for name,n in (("redirect-san",2),("redirect",564)):
                with (OUT/(name+".jsonl")).open("xb") as dst,(lab/(name+".log")).open("xb") as log:
                    sp.run([lab/name,lab/s.GEN],input=payload(params["rows"][:n]),stdout=dst,stderr=log,check=True)
            assert inputs()["source"]==meta["source"]
            s.save(OUT/"records.lock",{p.name:t.sha(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert t.load(OUT/"records.lock")=={p.name:t.sha(p) for p in OUT.iterdir() if p.name!="records.lock"}
        score(params["rows"])
