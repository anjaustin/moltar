"""Cross the letter row at the next input; use the echo experiment as control."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import readout as d

s = d.s
OUT = d.OUT.parent/"binding-state"
ALL = (1<<22)-1


def inputs():
    params = d.inputs()
    params["source"].update({k:s.digest(HERE/k) for k in ("state.c","state.py","STATE.md")})
    return params


def ops():
    for m in range(8):
        yield (63 if m&1 else 0) | (4032 if m&2 else 0) | (ALL-4095 if m&4 else 0)
    for j in range(16):
        mask = 65<<j if j<6 else 1<<(j+6)
        yield mask
        yield ALL-mask
    yield 4
    yield 256


def check(rows):
    baseline = d.e.read(rows,"echo")
    data = {}
    lines = (OUT/"state.jsonl").read_bytes().splitlines(keepends=True)
    it = iter(map(json.loads,lines))
    for i,x in enumerate(rows):
        for f in (0,1):
            assert next(it)==[i,f,-1,*baseline[i,f],-1,-1]
        for f in (0,1):
            for mask in ops():
                a,b,m,ids,z,choice,exact = next(it)
                assert (a,b,m)==(i,f,mask) and ids[-1]==7 and 7 not in ids[:-1]
                assert ids[0]==6977 and exact in (0,1) and choice in (-1,0,1)
                assert (choice!=-1)==(ids[:x["cut"]-2]==x["ids"][2:x["cut"]])
                if mask in (0,ALL) or exact:
                    assert exact and choice==1 and (ids,z)==baseline[i,f^bool(mask)]
                if choice==1:
                    assert z==baseline[i,f^bool(mask)][1]
                data[i,f,m] = ids,choice,exact
        if i==1:
            assert (OUT/"state-san.jsonl").read_bytes()==b"".join(lines[:2*(2+2*len(list(ops())))])
    assert not list(it) and len(lines)==len(data)+128
    print(len(lines),"records",s.digest(OUT/"records.lock"))
    print("mask: clocks, damage, suffixes, choice logits, all logits, early divergence")
    for m in ops():
        totals = [0]*6
        for i in range(64):
            for f in (0,1):
                ids,choice,exact = data[i,f,m]
                orig,donor = (baseline[i,k][0] for k in (f,1-f))
                change = orig[:6]!=donor[:6]
                hits = [change and ids[:6]==donor[:6],not change and ids[:6]!=orig[:6],
                        ids==donor,m and choice==1,m and exact,choice<0]
                totals = [x+y for x,y in zip(totals,hits)]
        print(m,":",*totals)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    params = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        params["build"] = {**s.build(lab),**{k:s.digest(lab/k) for k in ("state","state-san")}}
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(params,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(OUT/"freeze.json"),flush=True)
    else:
        meta = json.loads((OUT/"freeze.json").read_bytes())
        assert all(v==meta[k] for k,v in params.items())
        if action=="run":
            for name,n in (("state-san",2),("state",64)):
                payload = str(n)+"\n"+"".join(map(s.line,meta["rows"][:n]))
                with (OUT/(name+".jsonl")).open("xb") as dst,(lab/(name+".log")).open("xb") as log:
                    sp.run([lab/name,lab/s.GEN],input=payload.encode(),stdout=dst,stderr=log,check=True)
            assert inputs()["source"]==meta["source"]
            s.save(OUT/"records.lock",{p.name:s.digest(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert json.loads((OUT/"records.lock").read_bytes())=={
            p.name:s.digest(p) for p in OUT.iterdir() if p.name!="records.lock"}
        check(params["rows"])
