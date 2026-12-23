"""Cross route-prefix writes while recomputing the entire remaining prompt."""
from datetime import datetime, timezone
from math import fsum, isfinite
from pathlib import Path
import json
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t
import study as s

OUT = t.RAW/"binding-boundary"
ALL = (1<<22)-1
STRIDE = 3*16*64*4+2*8*64*2


def arms():
    for m in (0,63,4032,4095,ALL-4095,ALL-4032,ALL-63,ALL,-2,2,128,130,ALL-130):
        yield [m,-1,-1]
    for k in range(8):
        h = 1<<k
        yield [0,h,0]
        yield [0,255-h,0]
        yield [0,h,h]


def inputs():
    for name in ("binding-routes","binding-fresh","binding"):
        folder = t.RAW/name
        assert t.sha(folder/"records.lock")==t.LOCKS[name]
        for f,digest in t.load(folder/"records.lock").items():
            assert t.sha(folder/f)==digest
    old = t.load(t.RAW/"binding-routes/freeze.json")["rows"]
    rows = [[x["prompt"],x["ids"]] for x in old]
    new = list(t.fresh_cases(t.ledger("fresh.jsonl")))
    rows += [[new[j]["prompt"],new[j]["out"][-1]] for i in range(100) if not i&2 for j in (i,i^2)]
    assert len(rows)==164==len({tuple(r[0]) for r in rows})
    for i,(p,ids) in enumerate(rows):
        assert [k for k,(a,b) in enumerate(zip(p,rows[i^1][0])) if a!=b] in ([53,60],[53,61])
        assert ids[-1]==7 and len(p)==113 and p[53]!=rows[i^1][0][53]
        assert {p[53],rows[i^1][0][53]}=={p[71],p[79]} and p[95] in (p[71],p[79])
    names = ("BOUNDARY.md","boundary.c","boundary.py","study.py","read.c","clock_trace.py",
             "fresh.jsonl","pieces.tsv","../verification/pieces.py")
    return dict(rows=rows,arms=list(arms()),source={k:t.sha(HERE/k) for k in names})


def build(lab):
    ref = t.load(t.RAW/"binding/freeze.json")["build"]
    assert s.build(lab)==ref
    return {**ref,**{k:t.sha(lab/k) for k in ("boundary","boundary-san")}}


def run(lab,meta,name,pairs):
    payload = [f"{len(pairs)} {len(meta['arms'])}"]
    payload += [" ".join(map(str,x)) for x in meta["arms"]]
    for i in pairs:
        payload.append(" ".join(map(str,[i,*meta["rows"][i][0],*meta["rows"][i+1][0]])))
    with (OUT/(name+".jsonl")).open("xb") as f,(lab/(name+".log")).open("xb") as log:
        sp.run([lab/name,lab/s.GEN,OUT/(name+".bin")],input=("\n".join(payload)+"\n").encode(),
               stdout=f,stderr=log,check=True)


def probes(raw,rows,group):
    # Each question has three sets of 16 float queries and two sets
    # of eight FP16 keys. Adjacent query heads share a key head.
    counts = [[0]*16 for _ in range(3)]
    ties = 0
    for i in group:
        prompt = rows[i][0]
        start = i*STRIDE
        for j,pos in enumerate((71,79,95)):
            for h in range(16):
                q = struct.unpack_from("<64f",raw,start+256*(16*j+h))
                a,b = [struct.unpack_from("<64e",raw,start+3*4096+1024*f+128*(h//2)) for f in (0,1)]
                gap = fsum(x*(y-z) for x,y,z in zip(q,a,b))/8
                assert isfinite(gap)
                ties += gap==0
                counts[j][h] += gap*(1 if prompt[53]==prompt[pos] else -1)>0
    print("matching route preference by query (71,79,95)",counts,"ties",ties)


def report(meta):
    rows = meta["rows"]
    lines = (OUT/"boundary.jsonl").read_bytes().splitlines(keepends=True)
    keys = (OUT/"boundary.bin").read_bytes()
    n = 2*(1+len(meta["arms"]))
    assert len(lines)==82*n and len(keys)==164*STRIDE
    assert (OUT/"boundary-san.jsonl").read_bytes()==b"".join(lines[:n]+lines[32*n:33*n])
    assert (OUT/"boundary-san.bin").read_bytes()==keys[:2*STRIDE]+keys[64*STRIDE:66*STRIDE]
    old = {(i,op):(out,z) for i,op,mask,out,z in map(json.loads,
           (t.RAW/"binding-routes/routes.jsonl").read_bytes().splitlines()) if op=="n" or (op=="a" and mask==63)}
    original = t.load(t.RAW/"binding-routes/freeze.json")["rows"]
    data = {}
    stream = iter(map(json.loads,lines))
    for base in range(0,164,2):
        for i,k in [(base,-1),(base+1,-1)]+[(j,a) for j in (base,base+1) for a in range(n//2-1)]:
            ix,arm,ids,z,exact = next(stream)
            assert (ix,arm)==(i,k) and ids[-1]==7 and 7 not in ids[:-1] and len(z)==2 and all(map(isfinite,z))
            p,own = rows[i]
            if k<0:
                assert ids==own and exact==-1
            else:
                assert exact in (0,1,2,3)
                if k in (0,7):
                    assert exact&(1 if k==0 else 2)
                for f in (0,1):
                    if exact&(1<<f):
                        assert ids==rows[i^f][1]
                        if (own[0]==22531)==(ids[0]==22531):
                            assert z==data[i^f,-1][1]
            if i<64 and k in (-1,8):
                pos = original[i]["cut"]+70
                assert old[i,"n" if k<0 else "a"]==(ids,z if p[pos]==original[i]["low"] else z[::-1])
            data[i,k] = ids,z,exact
    assert not list(stream)
    print(len(lines),"records;",2*n,"sanitizer rows")
    for group in (range(64),range(64,164)):
        changed = {i for i in group if rows[i][1]!=rows[i^1][1]}
        print(len(group),"directions;",len(changed),"changed;",sum(len(rows[i][1]) for i in group)*65536,
              "logits per complete control")
        probes(keys,rows,group)
        print("arm, mask, transfers, pairs, damage, aligned, ordinal shifts, exact donor distributions")
        for k,arm in enumerate(meta["arms"]):
            transferred = set()
            damage = aligned = shift = exact = 0
            for i in group:
                p,own = rows[i]
                donor,other = rows[i^1]
                ids,z,flags = data[i,k]
                if i in changed:
                    if ids==other:
                        transferred.add(i)
                else:
                    damage += ids!=own
                exact += bool(flags&2)
                cut = (4 if p[75]!=p[82] else 6)+(own[0]==22531)
                if ids[:cut]==own[:cut]:
                    aligned += 1
                    a,b = data[i,-1][1]
                    shift += (z[0]-z[1]-a+b)*(1 if donor[53]==donor[95] else -1)>0
            print(k,arm,len(transferred),sum(i^1 in transferred for i in transferred)//2,
                  damage,aligned,shift,exact)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    meta = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        meta["build"] = build(lab)
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(meta,utc=datetime.now(timezone.utc).isoformat()))
        print(t.sha(OUT/"freeze.json"),flush=True)
    else:
        saved = t.load(OUT/"freeze.json")
        assert all(v==saved[k] for k,v in meta.items())
        if action=="run":
            run(lab,meta,"boundary-san",[0,64])
            run(lab,meta,"boundary",range(0,164,2))
            assert build(lab)==saved["build"] and inputs()["source"]==saved["source"]
            s.save(OUT/"records.lock",{p.name:t.sha(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert t.load(OUT/"records.lock")=={p.name:t.sha(p) for p in OUT.iterdir() if p.name!="records.lock"}
        print(t.sha(OUT/"records.lock"))
        report(meta)
