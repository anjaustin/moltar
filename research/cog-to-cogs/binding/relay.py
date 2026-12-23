"""One-step and one-head tests, with the entire pre-choice block as control."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import readout as d

s = d.s
OUT = d.OUT.parent/"binding-relay"


def plan():
    assert s.digest(d.OUT/"records.lock")=="70f8faa6dbf4caa027f3b7719ba6924e004bc6c2a771989ab6e265fafcba3e13"
    assert json.loads((d.OUT/"records.lock").read_bytes())=={
        p.name:s.digest(p) for p in d.OUT.iterdir() if p.name!="records.lock"}
    meta = d.inputs()
    meta["source"].update({k:s.digest(HERE/k) for k in ("relay.py","relay.c","RELAY.md")})
    return meta


def ops(cut):
    all_steps = (1<<(cut-2))-1
    yield all_steps,65535
    for t in range(cut-2):
        yield 1<<t,65535
        yield all_steps-(1<<t),65535
    for h in range(16):
        yield all_steps,1<<h
        yield all_steps,65535-(1<<h)


def check(rows):
    control = d.read(rows,"readout")
    data = {}
    lines = (OUT/"relay.jsonl").read_bytes().splitlines(keepends=True)
    it = iter(map(json.loads,lines))
    def take(i,f,t,h):
        idx,fb,steps,heads,ids,z = next(it)
        assert (i,f,t,h)==(idx,fb,steps,heads)
        assert ids[-1]==7 and 7 not in ids[:-1]
        x = rows[i]
        assert (len(z)==2)==(ids[:x["cut"]-2]==x["ids"][2:x["cut"]])
        data[i,f,t,h] = ids,z
        return ids,z
    for i,x in enumerate(rows):
        for f in (0,1):
            assert take(i,f,-1,0)==control[i,f,None]
        for f in (0,1):
            for j,(t,h) in enumerate(ops(x["cut"])):
                result = take(i,f,t,h)
                if not j:
                    assert result==control[i,f,(1,4,0)]
        if i==1:
            assert (OUT/"relay-san.jsonl").read_bytes()==b"".join(lines[:len(data)])
    assert not list(it) and len(data)==len(lines)
    print(len(data),"records",s.digest(OUT/"records.lock"))
    for cut in (5,7):
        group = [i for i,x in enumerate(rows) if x["cut"]==cut]
        print("cut",cut,"steps heads : first clock / both / damage / all suffix matches / changed prefix")
        for t,h in ops(cut):
            moved = set()
            damage = complete = prefix = 0
            for i in group:
                for f in (0,1):
                    base = data[i,f,-1,0][0]
                    donor = data[i,1-f,-1,0][0]
                    ids,z = data[i,f,t,h]
                    if base[:6]!=donor[:6]:
                        if ids[:6]==donor[:6]:
                            moved.add((i,f))
                    else:
                        damage += ids[:6]!=base[:6]
                    complete += ids==donor
                    prefix += not z
            print(t,h,":",len(moved),sum((i,0) in moved and (i,1) in moved for i in group),damage,complete,prefix)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    params = plan()
    if action!="check":
        lab = Path(args[0]).resolve()
        params["build"] = {**s.build(lab),**{k:s.digest(lab/k) for k in ("relay","relay-san")}}
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(params,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(OUT/"freeze.json"),flush=True)
    else:
        meta = json.loads((OUT/"freeze.json").read_bytes())
        assert all(v==meta[k] for k,v in params.items())
        if action=="run":
            for name,n in (("relay-san",2),("relay",64)):
                payload = str(n)+"\n"+"".join(map(s.line,meta["rows"][:n]))
                with (OUT/(name+".jsonl")).open("xb") as dst,(lab/(name+".log")).open("xb") as log:
                    sp.run([lab/name,lab/s.GEN],input=payload.encode(),stdout=dst,stderr=log,check=True)
            assert plan()["source"]==meta["source"]
            s.save(OUT/"records.lock",{p.name:s.digest(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert json.loads((OUT/"records.lock").read_bytes())=={
            p.name:s.digest(p) for p in OUT.iterdir() if p.name!="records.lock"}
        check(params["rows"])
