"""Readout test on each individual question and both feedback states."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import echo as e

s = e.s
OUT = e.OUT.parent/"binding-readout"
OPS = [(p,m,0) for p in range(3) for m in
       [63,7,56,*(m for k in range(6) for m in (1<<k,63-(1<<k)))]] + [(2,32,h) for h in (1,2)]


def inputs():
    assert s.digest(e.OUT/"records.lock")=="09493f2ed0b4e98e47cabfd6d97e51b0f1863d36a29da1f858def3f0dacf8a25"
    for k,v in json.loads((e.OUT/"records.lock").read_bytes()).items():
        assert s.digest(e.OUT/k)==v
    result = e.inputs()
    result["source"].update({k:s.digest(HERE/k) for k in ("readout.py","readout.c","READOUT.md")})
    return result


def read(rows,exe):
    endpoints = e.read(inputs()["rows"],"echo")
    it = iter(map(json.loads,(OUT/(exe+".jsonl")).read_bytes().splitlines()))
    def get(i,f,op):
        record = next(it)
        assert record[:5]==[i,f,*op]
        ids,v = record[5:]
        assert ids[-1]==7 and 7 not in ids[:-1]
        x = rows[i]
        assert (len(v)==2)==(ids[:x["cut"]-2]==x["ids"][2:x["cut"]])
        if op[1]<0:
            assert (ids,v)==endpoints[i,f]
        return ids,v
    data = {}
    for i in range(len(rows)):
        for f in range(2):
            data[i,f,None] = get(i,f,(0,-1,0))
        for f in range(2):
            for op in OPS:
                data[i,f,op] = get(i,f,op)
    assert not list(it)
    return data


def score(rows,data):
    for name in ("hour","minute"):
        group = [i for i,x in enumerate(rows) if x["field"]==name]
        changed = {i for i in group if data[i,0,None][0][:6]!=data[i,1,None][0][:6]}
        print(name,len(changed),"changed clocks;",len(group)-len(changed),"invariants")
        print("interval mask heads : donor clocks/both directions/unchanged base clocks/damaged invariants/"
              "all suffix transfers/identical donor logits/changed prefix")
        for op in OPS:
            same = damage = full = exact = divergent = 0
            moved = set()
            for i in group:
                for f in range(2):
                    base,_ = data[i,f,None]
                    donor,v = data[i,1-f,None]
                    ids,z = data[i,f,op]
                    if i in changed:
                        if ids[:6]==donor[:6]:
                            moved.add((i,f))
                        same += ids[:6]==base[:6]
                    else:
                        damage += ids[:6]!=base[:6]
                    full += ids==donor
                    exact += z==v
                    divergent += not z
            print(*op,":",len(moved),sum((i,0) in moved and (i,1) in moved for i in group),
                  same,damage,full,exact,divergent)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    params = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        params["build"] = {**s.build(lab),**{k:s.digest(lab/k) for k in ("readout","readout-san")}}
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(params,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(OUT/"freeze.json"))
    else:
        rows = params["rows"]
        f = json.loads((OUT/"freeze.json").read_bytes())
        assert all(f[k]==v for k,v in params.items())
        if action=="run":
            for exe,n in (("readout-san",2),("readout",64)):
                payload = str(n)+"\n"+"".join(map(s.line,rows[:n]))
                with (OUT/(exe+".jsonl")).open("xb") as out, (lab/(exe+".log")).open("xb") as log:
                    sp.run([lab/exe,lab/s.GEN],input=payload.encode(),stdout=out,stderr=log,check=True)
            assert inputs()["source"]==f["source"]
            s.save(OUT/"records.lock",{p.name:s.digest(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert json.loads((OUT/"records.lock").read_bytes())=={p.name:s.digest(p) for p in OUT.iterdir() if p.name!="records.lock"}
        data = read(rows,"readout")
        assert all(data[k]==v for k,v in read(rows[:2],"readout-san").items())
        score(rows,data)
