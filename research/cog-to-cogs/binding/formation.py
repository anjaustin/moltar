"""First attention reads at both minutes and all writes from the clock rows."""
from collections import Counter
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
import study as s

OUT = t.RAW/"binding-formation"
PARENT = "5536a6088036c5d2d7b5e85bb18e6c462cdea15d936e2b8c6062c57721153662"
STRIDE = 8192+256
ENTRY = 4*4096+2*113*1024
SIZE = 58*STRIDE+2*ENTRY


def inputs():
    for label,h in (("binding-writes",PARENT),("binding-fresh",t.LOCKS["binding-fresh"])):
        path = t.RAW/label
        assert t.sha(path/"records.lock")==h
        assert all(t.sha(path/k)==v for k,v in t.load(path/"records.lock").items())
    old = t.load(t.RAW/"binding-writes/freeze.json")["rows"]
    new = list(t.fresh_cases(t.ledger("fresh.jsonl")))
    rows = [[x["prompt"],x["ids"]] for x in old if x["field"]=="minute"]
    assert len(rows)==32
    rows.extend([x["prompt"],x["out"][-1]] for x in new if x["prompt"][75]==x["prompt"][82])
    assert len(rows)==len({tuple(x[0]) for x in rows})==92
    for j,(p,ids) in enumerate(rows):
        assert len(p)==113 and p[75]==p[82] and p[77]!=p[84] and p[95] in (p[71],p[79])
        q = rows[j^1][0]
        assert [k for k,(a,b) in enumerate(zip(p,q)) if a!=b]==[71,79] and p[71]==q[79] and p[79]==q[71]
        assert ids[-1]==7 and ids[6+(ids[0]==22531)] in (p[77],p[84])
    files = ("FORMATION.md","formation.c","formation.py","clock_trace.py","study.py","read.c",
             "fresh.jsonl","pieces.tsv","interventions.tsv","../verification/pieces.py")
    return dict(rows=rows,parents=[PARENT,t.LOCKS["binding-fresh"]],source={k:t.sha(HERE/k) for k in files})


def build(lab):
    original = s.build(lab)
    assert original==t.load(t.RAW/"binding/freeze.json")["build"]
    assert t.sha(lab/"pieces")==t.load(t.RAW/"binding-fresh/freeze.json")["build"]["pieces"]
    return {**original,**{k:t.sha(lab/k) for k in ("formation","formation-san","pieces")}}


def collect(lab,cfg):
    rows = cfg["rows"]
    for name,indices in (("formation-san",[0,32]),("formation",range(0,len(rows),2))):
        buf = [str(len(indices))]
        for i in indices:
            buf.append(" ".join(map(str,[i,*rows[i][0],*rows[i+1][0]])))
        with (OUT/(name+".jsonl")).open("xb") as f,(lab/(name+".log")).open("xb") as log:
            sp.run([lab/name,lab/s.GEN,OUT/(name+".bin")],input=("\n".join(buf)+"\n").encode(),
                   stdout=f,stderr=log,check=True)
    ids = sorted({v for _,_,tokens,*_ in load() for v in tokens})
    with (OUT/"pieces.txt").open("xb") as f:
        sp.run([lab/"pieces",lab/s.GEN],input=" ".join(map(str,ids)).encode(),stdout=f,stderr=sp.PIPE,check=True)
    assert build(lab)==cfg["build"] and inputs()["source"]==cfg["source"]
    s.save(OUT/"records.lock",{p.name:t.sha(p) for p in OUT.iterdir()})


def load():
    return list(map(json.loads,(OUT/"formation.jsonl").read_bytes().splitlines()))


def score(meta):
    rows = meta["rows"]
    results = load()
    table = {int(k):bytes.fromhex(v) for k,end,v in (x.split(" ") for x in (OUT/"pieces.txt").read_text().splitlines())
             if int(end)==(int(k)==7)}
    assert set(table)=={v for _,_,ids,*_ in results for v in ids}
    pieces = {**t.vocab("pieces.tsv"),**t.vocab("interventions.tsv")}
    for suffix,unit in (("bin",SIZE),("jsonl",58)):
        a,b = [(OUT/(k+"."+suffix)).read_bytes() for k in ("formation","formation-san")]
        if suffix=="jsonl":
            a,b = a.splitlines(keepends=True),b.splitlines(keepends=True)
        assert len(a)==46*unit and b==a[:unit]+a[16*unit:17*unit]
    raw = (OUT/"formation.bin").read_bytes()
    observed = {}
    both = Counter()
    for j,(i,m,ids,z,flag) in enumerate(results):
        pair,slot = divmod(j,58)
        a,b = (slot,-1) if slot<2 else divmod(slot-2,28)
        assert i==pair*2+a and m==b
        p,natural = rows[i]
        start = pair*SIZE+slot*STRIDE+(2*ENTRY if slot>=2 else 0)
        u,v,k = raw[start:start+4096],raw[start+4096:start+8192],raw[start+8192:start+STRIDE]
        assert len(z)==2 and all(map(math.isfinite,z)) and 2 not in ids
        cut = 6+(natural[0]==22531)
        if ids[:cut]==natural[:cut] and ids[cut] in (p[77],p[84]):
            assert z[0]!=z[1] and ids[cut]==p[77+7*(z[1]>z[0])]
        if m<0:
            assert ids==natural and flag==-1
            if i%2:
                offset = pair*SIZE+2*STRIDE
                x,y = raw[offset:offset+ENTRY],raw[offset+ENTRY:offset+2*ENTRY]
                assert x[:16384]==y[:16384]
                for h in (0,1):
                    start = 16384+113*1024*h
                    diff = tuple(pos for pos in range(113) if
                                 x[start+pos*1024:start+(pos+1)*1024]!=y[start+pos*1024:start+(pos+1)*1024])
                    both[h,diff] += 1
        else:
            assert flag in (0,1,2,3)
            for f in (0,1):
                if flag&(1<<f):
                    assert ids==rows[i^f][1]
            if m in (0,12,20):
                assert flag&1 and (u,v,k,z)==observed[i,-1][3:6]+(observed[i,-1][1],)
            if m==7:
                assert (u,v)==observed[i^1,-1][3:5]
            if m>=12:
                assert k==observed[i^(m&1),-1][5]
        text = t.decode(ids,table)
        letter = pieces[p[95]].strip().decode()
        clock = re.fullmatch(rf"(?:Bus )?{letter} (?:leaves|departs) at (\d\d:\d\d)\.",text)
        observed[i,m] = ids,z,flag,u,v,k,clock[1] if clock else None
    print("initial key/value changes",both)
    for g in (range(32),range(32,92)):
        print("group",g,"tokens recorded",sum(len(rows[i][1]) for i in g))
        print("arm, replies, pairs, damage, clocks, aligned, shifts, first and second early output matches, both late keys, exact scores, correct")
        for m in range(-1,28):
            c = [0]*11
            matches = set()
            for i in g:
                p,natural = rows[i]
                target = observed[i^1,-1]
                base = observed[i,-1]
                ids,z,flag,u,v,k,clock = observed[i,m]
                if natural!=target[0] and ids==target[0]:
                    matches.add(i)
                c[2] += natural==target[0] and ids!=natural
                c[3] += base[6]!=target[6] and clock==target[6]
                cut = 6+(natural[0]==22531)
                if natural[:cut]==ids[:cut]==target[0][:cut]:
                    c[4] += 1
                    c[5] += (z[0]-z[1]-base[1][0]+base[1][1])*(1 if p[95]==p[79] else -1)>0
                for j,val in enumerate((u,v,k)):
                    c[6+j] += val==target[3+j]
                c[9] += flag>=0 and bool(flag&2)
                pos = 75 if p[95]==p[71] else 82
                c[10] += clock==b"".join(pieces[v] for v in p[pos:pos+3]).decode()
            c[:2] = len(matches),sum(i^1 in matches for i in matches)//2
            print(m,*c)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        cfg["build"] = build(lab)
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(cfg,utc=datetime.now(timezone.utc).isoformat()))
        print(t.sha(OUT/"freeze.json"),flush=True)
    else:
        meta = t.load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action=="run":
            collect(lab,meta)
        else:
            assert action=="check"
        print(t.sha(OUT/"records.lock"),flush=True)
        assert t.load(OUT/"records.lock")=={k.name:t.sha(k) for k in OUT.iterdir() if k.name!="records.lock"}
        score(meta)
