"""Independent whole-prompt interventions on the route-record confound."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import study as s

RAW = s.ROOT/"build/cog-to-cogs/binding"
OPS = [(k,63) for k in "0123abkvKVlxdef"] + [
    (k,m) for bit in range(6) for k in "ab" for m in (1<<bit,63-(1<<bit))]


def plan():
    assert s.digest(RAW/"records.lock") == "5e1b95161a57ad286f75a3ecbf067b5369f8233410546c22aab7928204c98c71"
    for name,h in json.loads((RAW/"records.lock").read_bytes()).items():
        assert s.digest(RAW/name) == h
    cs = json.loads((RAW/"freeze.json").read_bytes())["rows"]
    obs = list(map(json.loads,(RAW/"main.jsonl").read_bytes().splitlines()))
    def delta(i,j):
        return (cs[i]["bits"][0]^cs[i]["bits"][3]^cs[i]["bits"][2]^cs[i]["bits"][4],
                sum(z[5]-z[6] if z[0]==i else z[6]-z[5] for z in (obs[2*i],obs[2*j])))
    rows = []
    for i,c in enumerate(cs):
        t,a,r,l,bus = c["bits"]
        assert obs[2*i][:5] == [i,i,-1,0,"n"]
        assert (c["goal"] == c["ids"][c["cut"]]) or (bus!=r and bus==l)
        assert cs[i^8]["ids"] == c["ids"]
        for j in (i^4,i^12):
            sign,shift = delta(i,j)
            assert shift*(-1 if sign else 1) > 0
            if c["goal"] != c["ids"][c["cut"]]:
                assert cs[j]["ids"][c["cut"]] == c["goal"]
        if not r:
            for j in (i,i^12):
                rows.append(dict(cs[j],logits=obs[2*j][5:7],original=j))
    assert sorted(x["original"] for x in rows)==list(range(64))
    return rows


def read(raw,name,rows):
    it = iter(map(json.loads,(raw/(name+".jsonl")).read_bytes().splitlines()))
    data = {}
    def take(i,op,mask):
        record = next(it)
        assert record[:3] == [i,op,mask]
        ids,values = record[3:]
        assert ids[-1] == 7 and 7 not in ids[:-1]
        if op in "n0":
            assert ids == rows[i]["ids"] and values == rows[i]["logits"]
        data[i,op,mask] = ids,values
    for i in range(len(rows)):
        take(i,"n",0)
    for i in range(len(rows)):
        for op,m in OPS:
            take(i,op,m)
    assert not list(it)
    return data


def score(rows,data):
    for field in ("hour","minute"):
        group = [i for i,c in enumerate(rows) if c["field"]==field]
        changed = [i for i in group if rows[i]["ids"]!=rows[i^1]["ids"]]
        print(field,len(changed),"changes;",len(group)-len(changed),"invariants")
        print("op mask : transferred directions / pairs / damaged invariants / same prefix / shifts / exact donor logits")
        for op,m in OPS:
            transfer = set()
            damaged = valid = moves = exact = 0
            for i in group:
                x,y = rows[i],rows[i^1]
                ids,v = data[i,op,m]
                if i in changed:
                    if ids==y["ids"]:
                        transfer.add(i)
                else:
                    damaged += ids!=x["ids"]
                assert x["goal"] == y["goal"] and x["ids"][:x["cut"]]==y["ids"][:x["cut"]]
                if ids[:x["cut"]] != x["ids"][:x["cut"]]:
                    continue
                valid += 1
                a,b = x["logits"]
                t,_,r,l,bus = y["bits"]
                moves += (v[0]-v[1]-(a-b))*(-1 if t^l^r^bus else 1) > 0
                exact += v == y["logits"]
            print(op,m,":",len(transfer),sum((i^1) in transfer for i in transfer)//2,damaged,valid,moves,exact)


def sources():
    return {**s.sources(), **{k:s.digest(HERE/k) for k in ("routes.c","routes.py","ROUTES.md")}}


if __name__ == "__main__":
    assert __debug__
    action,path,*args = sys.argv[1:]
    out = Path(path).resolve()
    rows = plan()
    if action != "check":
        lab = Path(args[0]).resolve()
        inputs = dict(rows=rows,source=sources(),
                      build={**s.build(lab),**{k:s.digest(lab/k) for k in ("routes","routes-san")}})
    if action == "freeze":
        out.mkdir(parents=True)
        s.save(out/"freeze.json",dict(inputs,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(out/"freeze.json"))
    else:
        meta = json.loads((out/"freeze.json").read_bytes())
        assert meta["rows"]==rows and meta["source"]==sources()
        if action == "run":
            assert dict(inputs,utc=meta["utc"]) == meta
            for name,n in (("routes-san",2),("routes",64)):
                payload = str(n)+"\n"+"".join(map(s.line,rows[:n]))
                with (out/(name+".jsonl")).open("x") as f, (lab/(name+".log")).open("x") as log:
                    sp.run([lab/name,lab/s.GEN],input=payload,text=True,stdout=f,stderr=log,check=True)
            assert meta["source"] == sources()
            s.save(out/"records.lock",{p.name:s.digest(p) for p in out.iterdir()})
        else:
            assert action == "check"
        assert json.loads((out/"records.lock").read_bytes()) == {p.name:s.digest(p) for p in out.iterdir() if p.name!="records.lock"}
        data = read(out,"routes",rows)
        assert all(data[k] == v for k,v in read(out,"routes-san",rows[:2]).items())
        score(rows,data)
