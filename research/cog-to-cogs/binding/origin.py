"""End-to-end effects of changing the labels after the first two convolutions."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import study as s

RAW = s.ROOT/"build/cog-to-cogs/binding"


def plan():
    assert s.digest(RAW/"records.lock") == "5e1b95161a57ad286f75a3ecbf067b5369f8233410546c22aab7928204c98c71"
    for name,h in json.loads((RAW/"records.lock").read_bytes()).items():
        assert s.digest(RAW/name) == h
    rows = json.loads((RAW/"freeze.json").read_bytes())["rows"]
    order = [k for field in ("hour","minute") for r in (0,1)
             for i,j in s.contrasts(rows,"label",field,r) if not rows[i]["bits"][3] for k in (i,j)]
    assert sorted(order) == list(range(64))
    return [rows[i] for i in order]


def original(rows):
    data = {}
    with (RAW/"main.bin").open("rb") as f:
        for x in sorted(rows,key=lambda x:(x["field"],x["bits"])):
            q = struct.unpack("<64f",f.read(256))
            k = [f.read(256)[:128] for _ in range(113+x["cut"])]
            assert len(f.read(256)) == 256
            pos = 75 if x["cut"] == 5 else 77
            data[x["source"]] = q, k[pos]+k[pos+7]
        assert not f.read()
    return [data[x["source"]] for x in rows]


def records(out, name, rows):
    gen = list(map(json.loads,(out/(name+".jsonl")).read_bytes().splitlines()))
    raw = (out/(name+".bin")).read_bytes()
    assert len(raw) == 256*len(gen) == 256*21*len(rows)
    checks = original(rows)
    result = {}
    for j,(i,m,ids) in enumerate(gen):
        k = raw[j*256:j*256+256]
        assert ids[-1] == 7 and 7 not in ids[:-1]
        if m == -1:
            assert j == i and ids == rows[i]["ids"] and k == checks[i][1]
        else:
            if m in (0,31):
                x = (i&~1)+(m==31)
                assert ids == rows[x]["ids"] and k == checks[x][1]
            if i%2:
                assert m in (0,1,30,31,32,33) and result[i-1,m] == (ids,k)
            else:
                assert 0 <= m < 34
        assert (i,m) not in result
        result[i,m] = ids,k
    return result


def score(rows, data):
    obs = original(rows)
    for field in ("hour","minute"):
        pairs = [i for i,x in enumerate(rows) if x["field"]==field and i%2==0]
        good = [i for i in pairs if all(rows[j]["ids"][rows[j]["cut"]] == rows[j]["goal"] for j in (i,i+1))]
        same = [i for i in pairs if rows[i]["ids"] == rows[i+1]["ids"]]
        assert len(good)+len(same) == len(pairs) == 16
        answers = {(i,m):data[i,m][0] for i in pairs for m in range(34)}
        keys = {(i,m):data[i,m][1] for i in pairs for m in range(34)}
        others = sum(a not in (rows[i]["ids"],rows[i+1]["ids"]) for (i,m),a in answers.items())
        def reverse(m):
            return (31-m) if m<32 else 65-m
        def count(m):
            return (sum(answers[i,m]==answers[i,31] and answers[i,reverse(m)]==answers[i,0] for i in good),
                    sum(answers[i,m]!=answers[i,0] or answers[i,reverse(m)]!=answers[i,0] for i in same),
                    sum(keys[i,m]==keys[i,31] and keys[i,reverse(m)]==keys[i,0] for i in pairs))
        best = max(count(m)[0] for m in range(32))
        size = min(bin(m).count("1") for m in range(32) if count(m)[0]==best)
        print(field,len(good),"eligible",len(same),"same",others,"other answers; best",best,
              [m for m in range(32) if bin(m).count("1")==size and count(m)[0]==best])
        print("transferred pairs / changed invariants / exact keys",
              {m:count(m) for m in (0,1,2,4,8,16,30,31,32,33)})
        # Independent binary64 diagnostic evaluated at the original
        # binary32 queries. This does not reproduce fused FP16 arithmetic.
        gap = {}
        for i in pairs:
            if rows[i]["bits"][-1]:
                continue
            j, = (j for j in pairs if rows[j]["bits"] == rows[i]["bits"][:-1]+[1])
            for m in range(34):
                assert keys[i,m] == keys[j,m]
                k = struct.unpack("<128e",keys[i,m])
                gap[i,m] = sum((u-v)*(k[n]-k[n+64]) for n,(u,v) in enumerate(zip(obs[i][0],obs[j][0])))/8
        print("favors K first", {m:sum(v>0 for (i,k),v in gap.items() if k==m) for m in (0,1,2,4,8,16,30,31,32,33)})
        for bit in (1,2,4,8,16):
            print(bit,"changed answers",sum(a!=answers[i,m+bit] for (i,m),a in answers.items() if m<32 and not m&bit),
                  "keys",sum(k!=keys[i,m+bit] for (i,m),k in keys.items() if m<32 and not m&bit),
                  "query interaction decreases",sum(v>gap[i,m+bit] for (i,m),v in gap.items() if m<32 and not m&bit))


def sources():
    return {**s.sources(), **{k:s.digest(HERE/k) for k in ("origin.c","origin.py","ORIGIN.md")}}


if __name__ == "__main__":
    assert __debug__
    action, path, *args = sys.argv[1:]
    out = Path(path).resolve()
    rows = plan()
    if action != "check":
        lab = Path(args[0]).resolve()
        inputs = dict(rows=rows, source=sources(),
                      build={**s.build(lab),**{k:s.digest(lab/k) for k in ("origin","origin-san")}})
    if action == "freeze":
        out.mkdir(parents=True)
        s.save(out/"freeze.json",dict(inputs,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(out/"freeze.json"),flush=True)
    else:
        meta = json.loads((out/"freeze.json").read_bytes())
        assert meta["rows"] == rows and meta["source"] == sources()
        if action == "run":
            assert dict(inputs,utc=meta["utc"]) == meta
            for name,n in (("origin-san",2),("origin",64)):
                payload = str(n)+"\n"+"".join(map(s.line,rows[:n]))
                with (out/(name+".jsonl")).open("x") as f, (lab/(out.name+"-"+name+".log")).open("x") as log:
                    sp.run([lab/name,lab/s.GEN,out/(name+".bin")],input=payload,text=True,stdout=f,stderr=log,check=True)
            assert meta["source"] == sources()
            s.save(out/"records.lock",{p.name:s.digest(p) for p in out.iterdir()})
        else:
            assert action == "check"
        assert json.loads((out/"records.lock").read_bytes()) == {p.name:s.digest(p) for p in out.iterdir() if p.name!="records.lock"}
        data = records(out,"origin",rows)
        assert all(data[k] == v for k,v in records(out,"origin-san",rows[:2]).items())
        score(rows,data)
