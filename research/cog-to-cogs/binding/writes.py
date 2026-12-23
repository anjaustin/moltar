"""Decompose the transmission of the four post-convolution vectors."""
from datetime import datetime, timezone
import json
from math import fsum
from pathlib import Path
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import origin as o

s = o.s
OUT = o.RAW.parent/"binding-writes"
EARLY = o.RAW.parent/"binding-origin"
ALL = (1<<20)-1


def masks():
    yield from (0,63,4032,4095,ALL-4095,ALL-4032,ALL-63,ALL)
    for j in range(14):
        mask = 65<<j if j<6 else 1<<(6+j)
        yield mask
        yield ALL-mask
    for j in range(12):
        yield 1<<j


def inputs():
    assert s.digest(EARLY/"records.lock")=="ea507eb8f11fc9820d72d3eb075a5761bee3977209db463eae3640110ca1a84e"
    for k,h in json.loads((EARLY/"records.lock").read_bytes()).items():
        assert s.digest(EARLY/k)==h
    rows = o.plan()
    old = o.records(EARLY,"origin",rows)
    for i,x in enumerate(rows):
        assert old[i&~1,3 if i%2 else 28][0]==x["ids"]
    return dict(rows=rows,masks=list(masks()),source={**o.sources(),**{
        k:s.digest(HERE/k) for k in ("writes.c","writes.py","WRITES.md")}})


def score(rows):
    old = o.records(EARLY,"origin",rows)
    q = [v[0] for v in o.original(rows)]
    main = list(map(json.loads,(o.RAW/"main.jsonl").read_bytes().splitlines()))
    logits = {x["source"]:main[2*j][5:7] for j,x in enumerate(sorted(rows,key=lambda x:(x["field"],x["bits"])))}
    lines = (OUT/"writes.jsonl").read_bytes().splitlines(keepends=True)
    raw = (OUT/"writes.bin").read_bytes()
    assert len(raw)==len(lines)*256==64*(3+len(list(masks())))*256
    n = 2*(3+len(list(masks())))
    assert (OUT/"writes-san.jsonl").read_bytes()==b"".join(lines[:n])
    assert (OUT/"writes-san.bin").read_bytes()==raw[:256*n]
    it = iter(enumerate(map(json.loads,lines)))
    results = {}
    for i,x in enumerate(rows):
        for j,m in [(i^1,-1),(i,-1),(i,-2),*((i,k) for k in masks())]:
            ix,(a,b,ids,z,exact) = next(it)
            key = raw[256*ix:256*(ix+1)]
            assert (a,b)==(j,m) and ids[-1]==7 and 7 not in ids[:-1]
            y = rows[j]
            assert (len(z)==2)==(ids[:y["cut"]]==y["ids"][:y["cut"]])
            if m==-1:
                assert (ids,key)==old[j,-1] and z==logits[y["source"]]
            if m==-2:
                assert (ids,key)==old[i&~1,28 if i%2 else 3]
            if m>=0:
                assert 0<=exact<=3
                for f in (0,1):
                    if exact&(1<<f) or m==f*ALL:
                        assert exact&(1<<f) and (ids,z)==results[i,-1-f][:2]
                    if m==f*ALL:
                        assert key==results[i,-1-f][2]
            if j==i:
                results[i,m] = ids,z,key,exact
    assert not list(it)
    print(len(lines),s.digest(OUT/"records.lock"))
    for start in (0,32):
        group = range(start,start+32)
        print(start,"changed / pairs / damage / aligned / margin / key shift / exact keys / exact logits")
        for m in masks():
            moved = set()
            damage = valid = margin = shift = keys = full = 0
            for i in group:
                x,y = rows[i],rows[i^1]
                ids,z,key,exact = results[i,m]
                if x["ids"]!=y["ids"]:
                    if ids==y["ids"]:
                        moved.add(i)
                else:
                    damage += ids!=x["ids"]
                base,orig = results[i,-1][1:3]
                if z:
                    valid += 1
                    margin += (z[0]-z[1]-base[0]+base[1])*(1 if y["low"]==y["goal"] else -1)>0
                def gap(k):
                    v = struct.unpack("<128e",k)
                    return fsum(u*(a-b) for u,a,b in zip(q[i],v[:64],v[64:]))/8
                sign = 1 if y["prompt"][70+y["cut"]]==y["goal"] else -1
                shift += sign*(gap(key)-gap(orig))>0
                keys += key==results[i,-2][2]
                full += bool(exact&2)
            print(m,len(moved),sum(i^1 in moved for i in moved)//2,damage,valid,margin,shift,keys,full)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    params = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        params["build"] = {**s.build(lab),**{k:s.digest(lab/k) for k in ("writes","writes-san")}}
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(params,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(OUT/"freeze.json"),flush=True)
    else:
        meta = json.loads((OUT/"freeze.json").read_bytes())
        assert all(meta[k]==v for k,v in params.items())
        if action=="run":
            for name,n in (("writes-san",2),("writes",64)):
                ops = params["masks"]
                payload = f"{n} {len(ops)}\n"+" ".join(map(str,ops))+"\n"+"".join(map(s.line,params["rows"][:n]))
                with (OUT/(name+".jsonl")).open("xb") as dst,(lab/(name+".log")).open("xb") as log:
                    sp.run([lab/name,lab/s.GEN,OUT/(name+".bin")],input=payload.encode(),stdout=dst,stderr=log,check=True)
            assert inputs()["source"]==meta["source"]
            s.save(OUT/"records.lock",{p.name:s.digest(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert json.loads((OUT/"records.lock").read_bytes())=={
            p.name:s.digest(p) for p in OUT.iterdir() if p.name!="records.lock"}
        score(params["rows"])
