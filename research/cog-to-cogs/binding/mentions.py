"""Reconstruct all four groups and test both directions of every subset."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import relay

s = relay.s
OUT = relay.OUT.parent/"binding-mentions"


def plan():
    assert s.digest(relay.OUT/"records.lock")=="b5807be9e6dfb14415d99a936d3d36e48ed39cfffc62cc30034fe589a30535b0"
    assert json.loads((relay.OUT/"records.lock").read_bytes())=={
        p.name:s.digest(p) for p in relay.OUT.iterdir() if p.name!="records.lock"}
    meta = relay.plan()
    meta["source"].update({k:s.digest(HERE/k) for k in ("mentions.py","mentions.c","MENTIONS.md")})
    return meta


def score(rows):
    echo = relay.d.e.read(rows,"echo")
    lines = (OUT/"mentions.jsonl").read_bytes().splitlines(keepends=True)
    assert (OUT/"mentions-san.jsonl").read_bytes()==b"".join(lines[:68])
    it = iter(map(json.loads,lines))
    obs = {}
    for i,x in enumerate(rows):
        for f in (0,1):
            a,b,m,ids,z,scores = next(it)
            assert [a,b,m]==[i,f,-1] and (ids,z)==echo[i,f] and len(scores)==115
            obs[i,f,-1] = scores
        for f in (0,1):
            for m in range(16):
                a,b,c,ids,z,scores = next(it)
                assert [a,b,c]==[i,f,m] and not scores and ids[-1]==7 and 7 not in ids[:-1]
                assert (len(z)==2)==(ids[:x["cut"]-2]==x["ids"][2:x["cut"]])
                if m==0:
                    assert (ids,z)==echo[i,f]
                obs[i,f,m] = ids,z
    assert not list(it)
    print(len(lines),s.digest(OUT/"records.lock"))
    for group in (range(32),range(32,64)):
        pairs = [(i,f) for i in group for f in (0,1)]
        for f in (0,1):
            counts = Counter()
            for i in group:
                ids = rows[i]["prompt"]
                last = 60 if ids[60] in (ids[71],ids[79]) else 61
                scores = obs[i,f,-1]
                counts["max",scores.index(max(scores))]+=1
                for k,u,v in (("route",53,last),("table",71,79)):
                    assert {ids[u],ids[v]}=={ids[71],ids[79]}
                    counts[k,ids[u if scores[u]>scores[v] else v]==rows[i^f]["ids"][1]]+=1
                counts["question beats table",scores[95]>max(scores[71],scores[79])]+=1
            print(group.start,f,dict(counts))
        print("mask: clocks, damage, donor suffix, same as whole head, same as base, changed prefix")
        for m in range(16):
            hits = [0]*6
            for i,f in pairs:
                base,donor = (echo[i,j][0] for j in (f,1-f))
                ids,z = obs[i,f,m]
                change = base[:6]!=donor[:6]
                vals = (change and ids[:6]==donor[:6],not change and ids[:6]!=base[:6],
                        ids==donor,ids==obs[i,f,15][0],ids==base,not z)
                hits = [a+b for a,b in zip(hits,vals)]
            print(m,":",*hits)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    params = plan()
    if action!="check":
        lab = Path(args[0]).resolve()
        params["build"] = {**s.build(lab),**{k:s.digest(lab/k) for k in ("mentions","mentions-san")}}
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(params,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(OUT/"freeze.json"),flush=True)
    else:
        meta = json.loads((OUT/"freeze.json").read_bytes())
        assert all(v==meta[k] for k,v in params.items())
        if action=="run":
            for name,n in (("mentions-san",2),("mentions",64)):
                payload = str(n)+"\n"+"".join(map(s.line,meta["rows"][:n]))
                with (OUT/(name+".jsonl")).open("xb") as dst,(lab/(name+".log")).open("xb") as log:
                    sp.run([lab/name,lab/s.GEN],input=payload.encode(),stdout=dst,stderr=log,check=True)
            assert plan()["source"]==meta["source"]
            s.save(OUT/"records.lock",{p.name:s.digest(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert json.loads((OUT/"records.lock").read_bytes())=={
            p.name:s.digest(p) for p in OUT.iterdir() if p.name!="records.lock"}
        score(params["rows"])
