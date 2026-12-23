"""One route letter, one block 5 key, complete greedy answers."""
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import repetition as panel

t,s = panel.t,panel.s
OUT = t.RAW/"binding-one_key"
PARENT = "d8fd79f379a1ee16312ca92923b1dc2a1fc9f8da0a999ab7a1ffb017b9f36b44"
STRIDE = (3*2*64+2*32+3*2*4*2)*4


def inputs():
    assert t.sha(panel.OUT/"freeze.json")==PARENT
    host = panel.records("host")
    idx = [i+j+2*k for i in range(0,900,9) for j in (0,1) for k in range(4)]
    rows = [[host[n][3],host[n][4]] for n in idx]
    assert len(rows)==800==len({tuple(p) for p,_ in rows})
    for i,(p,_) in enumerate(rows):
        assert len(p)==113 and p[95] in (p[71],p[79])
        for k in (1,2,8):
            change = [j for j,v in enumerate(p) if v!=rows[i^k][0][j]]
            assert change==([71,79] if k==8 else [53+8*((i>>2&1)^(k==1))])
    files = ["ONE_KEY.md","one_key.c","one_key.py","read.c","study.py","clock_trace.py","repetition.py",
             "fresh.py","order.py","focus.py","../verification/pieces.py","../verification/run.py"]
    files.extend(f"../../../build/cog-to-cogs/binding-repetition/host-{j}.jsonl" for j in range(50))
    return dict(source={k:t.sha(HERE/k) for k in files},parent=PARENT,rows=rows,idx=idx)


def build(lab):
    original = s.build(lab)
    assert original==t.load(t.RAW/"binding/freeze.json")["build"]
    assert t.sha(lab/"pieces")==t.load(t.RAW/"binding-fresh/freeze.json")["build"]["pieces"]
    return {**original,**{k:t.sha(lab/k) for k in ("one_key","one_key-san","pieces")}}


def lines():
    return list(map(json.loads,(OUT/"one_key.jsonl").read_bytes().splitlines()))


def generate(lab,cfg):
    for exe,count in (("one_key-san",1),("one_key",200)):
        payload = str(count)+"\n"+"".join(" ".join(map(str,p))+"\n" for p,_ in cfg["rows"][:count*4])
        with (OUT/(exe+".jsonl")).open("xb") as dst,(lab/(exe+".log")).open("xb") as log:
            sp.run([lab/exe,lab/s.GEN,OUT/(exe+".bin")],input=payload.encode(),stdout=dst,stderr=log,check=True)
    tokens = sorted({v for _,_,ids,*_ in lines() for v in ids})
    with (OUT/"pieces.txt").open("xb") as dst:
        sp.run([lab/"pieces",lab/s.GEN],input=" ".join(map(str,tokens)).encode(),stdout=dst,stderr=sp.PIPE,check=True)
    assert build(lab)==cfg["build"] and inputs()["source"]==cfg["source"]
    s.save(OUT/"records.lock",{f.name:t.sha(f) for f in OUT.iterdir()})


def contrasts(raw,rows):
    assert len(raw)==800*STRIDE
    assert (OUT/"one_key-san.bin").read_bytes()==raw[:4*STRIDE]
    scores = []
    for i,(p,_) in enumerate(rows):
        x = raw[i*STRIDE:(i+1)*STRIDE]
        assert x[1536:1792]==raw[(i^8)*STRIDE+1536:(i^8)*STRIDE+1792]
        z = struct.unpack_from("<48f",x,1792)
        assert all(map(math.isfinite,z))
        scores.append(z)
    counts = Counter()
    for i,(p,_) in enumerate(rows):
        for bit in (1,2):
            yes,no = i&~bit,i|bit
            a = next(j for j in (53,61) if rows[yes][0][j]!=rows[no][0][j])
            name = rows[yes][0][a]
            assert (name==p[95])==(bit==2) and name in (p[71],p[79])
            x = i if p[71]==name else i^8
            for head in (2,3):
                for j in (0,1,2):
                    if j!=2 and i&8:
                        continue  # Count once per pair of timetable queries.
                    def delta(q):
                        offset = j*16+(head-2)*8+(a==61)
                        return scores[q][offset+2*(yes%4)]-scores[q][offset+2*(no%4)]
                    if j==2:
                        value = delta(i)
                    else:
                        value = delta(x^(8*j))-delta(x^(8*(1-j)))
                    counts[head,j,bit,1 if value>0 else -1 if value<0 else 0] += 1
    for h in (2,3):
        for j,pos in enumerate((71,79,95)):
            print("head",h,"position",pos,"positive/zero/negative for A and B",
                  [[counts[h,j,bit,sgn] for sgn in (1,0,-1)] for bit in (2,1)])
    return counts


def report(meta):
    rows = meta["rows"]
    table = {int(i):bytes.fromhex(x) for i,e,x in (s.split(" ") for s in (OUT/"pieces.txt").read_text().splitlines())
             if int(e)==(int(i)==7)}
    data = lines()
    assert len(data)==3200 and set(table)=={v for _,_,ids,*_ in data for v in ids}
    assert list(map(json.loads,(OUT/"one_key-san.jsonl").read_bytes().splitlines()))==data[:16]
    expected = []
    for i in range(0,800,4):
        expected += [(j,-1) for j in range(i,i+4)]+[(j,m) for j in range(i,i+4) for m in range(3)]
    assert [(i,k) for i,k,*_ in data]==expected
    examples = t.load(panel.OUT/"freeze.json")["examples"]
    obs = {}
    for i,k,ids,z,flag,pos in data:
        p,own = rows[i]
        assert len(z)==2 and all(map(math.isfinite,z)) and 2 not in ids
        if k<0:
            assert ids==own and flag==pos==-1
        else:
            assert flag in (0,1)
            if k==0:
                assert flag and pos==-1
            else:
                assert pos in (53,61) and p[pos]!=rows[i^k][0][pos]
            if flag:
                assert ids==own and z==obs[i,-1][1]
        target = examples[meta["idx"][i]]
        grade = panel.f.grade(target,t.decode(ids,table))
        obs[i,k] = ids,z,grade=="correct",flag
    print(len(data),"records, 16 sanitizer,",len(table),"pieces, control logits",sum(len(v) for p,v in rows)*65536)
    contrasts((OUT/"one_key.bin").read_bytes(),rows)
    for k in (2,1):
        c = Counter()
        for i,(p,own) in enumerate(rows):
            ids,z,ok,flag = obs[i,k]
            alt,other,_,_ = obs[i^k,-1]
            _,orig,old,_ = obs[i,-1]
            c["changed"] += own!=alt
            c["matched"] += own!=alt and ids==alt
            c["both"] += i<(i^k) and own!=alt and ids==alt and obs[i^k,k][0]==own
            c["disrupted"] += own==alt and ids!=own
            c["exact own scores"] += flag
            c["before"] += old
            c["correct"] += ok
            c["gain"] += ok and not old
            c["loss"] += old and not ok
            cut = (4 if p[75]!=p[82] else 6)+(own[0]==22531)
            if own[:cut]==ids[:cut]==alt[:cut]:
                c["aligned"] += 1
                delta = z[0]-z[1]-(orig[0]-orig[1])
                c["same direction"] += delta*(other[0]-other[1]-(orig[0]-orig[1]))>0
        print("change","A" if k==2 else "B",dict(c))
        for j,mode in ((0,"AB"),(4,"BA")):
            print(mode,"base, natural, single key",
                  Counter((obs[i,-1][2],obs[i^k,-1][2],obs[i,k][2]) for i in range(j,800,8)))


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
            generate(lab,cfg)
        else:
            assert action=="check"
        print(t.sha(OUT/"records.lock"))
        assert t.load(OUT/"records.lock")=={p.name:t.sha(p) for p in OUT.iterdir() if p.name!="records.lock"}
        report(meta)
