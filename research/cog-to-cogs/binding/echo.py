"""Factor the subject in the question from the one fed back to the decoder."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import study as s

RAW = s.ROOT/"build/cog-to-cogs/binding"
OUT = RAW.parent/"binding-echo"
OPS = [(q,f,0,0,0,0) for q in range(2) for f in range(2)] + [
    (0,0,63,a,b,t) for a,b,t in ((0,19,0),(0,19,1),(0,1,0),(1,5,0),(0,5,0),(5,19,0))] + [
    (0,0,m,0,19,0) for k in range(6) for m in (1<<k,63-(1<<k))]


def inputs():
    assert s.digest(RAW/"records.lock")=="5e1b95161a57ad286f75a3ecbf067b5369f8233410546c22aab7928204c98c71"
    for k,v in json.loads((RAW/"records.lock").read_bytes()).items():
        assert s.digest(RAW/k)==v
    rows = json.loads((RAW/"freeze.json").read_bytes())["rows"]
    old = list(map(json.loads,(RAW/"main.jsonl").read_bytes().splitlines()))
    for i,x in enumerate(rows):
        y = rows[i^1]
        assert [k for k,(a,b) in enumerate(zip(x["prompt"],y["prompt"])) if a!=b]==[95]
        assert x["goal"]!=y["goal"] and x["ids"][1]==x["prompt"][95]
        assert x["ids"][0]==y["ids"][0] and x["ids"][2:x["cut"]]==y["ids"][2:x["cut"]]
        assert old[2*i][:5]==[i,i,-1,0,"n"]
        x["logits"] = old[2*i][5:7]
    return dict(rows=rows,source={**s.sources(),**{k:s.digest(HERE/k) for k in ("echo.py","echo.c","ECHO.md")}})


def read(rows,exe):
    it = iter(map(json.loads,(OUT/(exe+".jsonl")).read_bytes().splitlines()))
    def get(i,op):
        record = next(it)
        assert record[:7]==[i,*op]
        ids,logits = record[7:]
        assert ids[-1]==7 and 7 not in ids[:-1]
        if op[2]<=0 and op[0]==op[1]:
            x = rows[i^op[0]]
            assert ids==x["ids"][2:] and logits==x["logits"]
        return ids,logits
    for i in range(len(rows)):
        get(i,(0,0,-1,0,0,0))
    data = {(i,k):get(i,op) for i in range(len(rows)) for k,op in enumerate(OPS)}
    assert not list(it)
    for i in range(len(rows)):
        for k in range(4):
            assert data[i,k]==data[i^1,3-k]
    return data


def score(rows,data):
    for field in ("hour","minute"):
        group = [i for i,c in enumerate(rows) if c["field"]==field]
        changed = {i for i in group if data[i,0][0]!=data[i,3][0]}
        assert all(rows[i]["goal"]==rows[i]["ids"][rows[i]["cut"]] for i in changed)
        print(field,len(changed),"changed directions",len(group)-len(changed),"invariant")
        print("op : transfer/double/damage/same prefix/toward donor/equal to question change")
        for k,op in enumerate(OPS):
            transfer = set()
            damaged = valid = toward = equal = 0
            for i in group:
                x,y = rows[i],rows[i^1]
                ids,v = data[i,k]
                if i in changed:
                    if ids == y["ids"][2:]:
                        transfer.add(i)
                else:
                    damaged += ids!=x["ids"][2:]
                equal += data[i,k]==data[i,2]
                if ids[:x["cut"]-2]!=x["ids"][2:x["cut"]]:
                    continue
                valid += 1
                a,b = x["logits"]
                toward += (v[0]-v[1]-(a-b))*(1 if y["goal"]==x["low"] else -1)>0
            print(k,op,":",len(transfer),sum((i^1) in transfer for i in transfer)//2,damaged,valid,toward,equal)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    params = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        params["build"] = {**s.build(lab),**{k:s.digest(lab/k) for k in ("echo","echo-san")}}
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(params,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(OUT/"freeze.json"))
    else:
        rows = params["rows"]
        f = json.loads((OUT/"freeze.json").read_bytes())
        assert all(f[k]==v for k,v in params.items())
        if action=="run":
            for exe,n in (("echo-san",2),("echo",64)):
                payload = str(n)+"\n"+"".join(map(s.line,rows[:n]))
                with (OUT/(exe+".jsonl")).open("xb") as out, (lab/(exe+".log")).open("xb") as log:
                    sp.run([lab/exe,lab/s.GEN],input=payload.encode(),stdout=out,stderr=log,check=True)
            assert inputs()["source"]==f["source"]
            s.save(OUT/"records.lock",{p.name:s.digest(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert json.loads((OUT/"records.lock").read_bytes())=={p.name:s.digest(p) for p in OUT.iterdir() if p.name!="records.lock"}
        data = read(rows,"echo")
        assert all(data[k]==v for k,v in read(rows[:2],"echo-san").items())
        score(rows,data)
