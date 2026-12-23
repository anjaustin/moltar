"""Separate the effects of the two readers of block 5 shared key 1."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t
import study

BASE = t.RAW/"binding-boundary"
OUT = t.RAW/"binding-receivers"
LOCK = "8ab9497fca7fe3924d1e80518cbc4bc994d565c5b7872dd85c3a84bd8eb53f98"
MASKS = [0,255,31,224,111,144,15,96,1,2,3,4,5,8,16,32,64,128,254,251,223,127,256,257]


def inputs():
    assert t.sha(BASE/"records.lock")==LOCK
    assert all(t.sha(BASE/k)==v for k,v in t.load(BASE/"records.lock").items())
    names = ("RECEIVERS.md","receivers.c","receivers.py","read.c","study.py","clock_trace.py",
             "pieces.tsv","interventions.tsv","../verification/pieces.py")
    return dict(parent=LOCK,rows=t.load(BASE/"freeze.json")["rows"],masks=MASKS,
                source={k:t.sha(HERE/k) for k in names})


def build(lab):
    base = study.build(lab)
    assert base==t.load(t.RAW/"binding/freeze.json")["build"]
    return {**base,**{k:t.sha(lab/k) for k in ("receivers","receivers-san")}}


def run(lab,meta,name,pairs):
    payload = [f"{len(pairs)} {len(MASKS)}"," ".join(map(str,MASKS))]
    for i in pairs:
        payload.append(" ".join(map(str,[i,*meta["rows"][i][0],*meta["rows"][i+1][0]])))
    with (OUT/(name+".jsonl")).open("xb") as f,(lab/(name+".log")).open("xb") as log:
        sp.run([lab/name,lab/study.GEN],input=("\n".join(payload)+"\n").encode(),stdout=f,stderr=log,check=True)


def report(meta):
    rows = meta["rows"]
    pieces = {**t.vocab("pieces.tsv"),**t.vocab("interventions.tsv")}
    source = {(i,m):(ids,z) for i,m,ids,z,flags in map(json.loads,(BASE/"boundary.jsonl").read_bytes().splitlines())}
    lines = (OUT/"receivers.jsonl").read_bytes().splitlines(keepends=True)
    stride = 2*(2+len(MASKS))
    assert len(lines)==82*stride
    assert (OUT/"receivers-san.jsonl").read_bytes()==b"".join(lines[:stride]+lines[32*stride:33*stride])
    data = {}
    it = iter(map(json.loads,lines))
    checks = 0
    for i in range(0,164,2):
        for j,m in [(i,-1),(i+1,-1)]+[(j,k) for j in (i,i+1) for k in [-2,*MASKS]]:
            n,k,ids,z,flags,count = next(it)
            assert (n,k)==(j,m) and ids[-1]==7 and not {2,7}.intersection(ids[:-1])
            assert count==(2*(len(ids)-1) if 0<m<255 else 0)
            checks += count
            assert len(z)==2 and all(map(math.isfinite,z))
            if m<0:
                assert flags==-1 and (ids,z)==source[j,-1 if m==-1 else 16]
            else:
                assert flags in (0,1,2,3)
                for bit,end,control in ((1,-1,0),(2,-2,255)):
                    if flags&bit:
                        assert (ids,z)==data[j,end][:2]
                    if m==control:
                        assert flags&bit
            data[j,m] = ids,z,flags
    print(len(data),"records;",2*stride,"sanitizer;",checks,"exact decoder heads;",checks*64,"coordinates")
    for group in (range(64),range(64,164)):
        expected = {}
        for i in group:
            who,clock,*_ = t.parse(rows[i][0],pieces)
            expected[i] = (who,clock)
        changed = {i for i in group if rows[i][1]!=data[i,-2][0]}
        other = {i for i in group if rows[i][1]!=rows[i^1][1]}
        print(len(group),"natural vs shared-key changes",len(changed),"vs route changes",len(other),
              "control logits",[65536*sum(len(data[i,m][0]) for i in group) for m in (-1,-2)])
        print("mask, key transfers/damage, order transfers/pairs/damage, aligned/ordinal, exact key, correct")
        for m in [-1,-2,*MASKS]:
            moves = set()
            hit = damage = disrupted = aligned = ordinal = exact = correct = 0
            for i in group:
                prompt,own = rows[i]
                ids,z,f = data[i,m]
                hit += i in changed and ids==data[i,-2][0]
                damage += i not in changed and ids!=own
                if i in other and ids==rows[i^1][1]:
                    moves.add(i)
                disrupted += i not in other and ids!=own
                cut = (4 if prompt[75]!=prompt[82] else 6)+(own[0]==22531)
                if ids[:cut]==own[:cut]:
                    aligned += 1
                    a,b = data[i,-1][1]
                    ordinal += (z[0]-z[1]-a+b)*(1 if prompt[53]!=prompt[95] else -1)>0
                exact += m==-2 or (m>=0 and bool(f&2))
                if all(j in pieces for j in ids):
                    match = re.fullmatch(r"(?:Bus )?([A-Z]) (?:leaves|departs) at (\d\d:\d\d)\.",t.decode(ids,pieces))
                    correct += bool(match and match.groups()==expected[i])
                else:
                    print("unseen token",i,m,ids)
            print(m,hit,damage,len(moves),sum(i^1 in moves for i in moves)//2,disrupted,aligned,ordinal,exact,correct)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        cfg["build"] = build(lab)
    if action=="freeze":
        OUT.mkdir()
        study.save(OUT/"freeze.json",dict(cfg,utc=datetime.now(timezone.utc).isoformat()))
        print(t.sha(OUT/"freeze.json"),flush=True)
    else:
        meta = t.load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action=="run":
            run(lab,meta,"receivers-san",[0,64])
            run(lab,meta,"receivers",range(0,164,2))
            assert build(lab)==meta["build"] and inputs()["source"]==meta["source"]
            study.save(OUT/"records.lock",{k.name:t.sha(k) for k in OUT.iterdir()})
        else:
            assert action=="check"
        print(t.sha(OUT/"records.lock"))
        assert t.load(OUT/"records.lock")=={k.name:t.sha(k) for k in OUT.iterdir() if k.name!="records.lock"}
        report(meta)
