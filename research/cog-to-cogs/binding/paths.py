"""Frozen prefill interventions, both directions on every printed-label swap."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study as s


def plan():
    root = s.ROOT/"build/cog-to-cogs/binding"
    assert s.digest(root/"records.lock") == "5e1b95161a57ad286f75a3ecbf067b5369f8233410546c22aab7928204c98c71"
    assert s.digest(root/"freeze.json") == "8165744f2eacab31194e91ab2882ab98cac7d4e39e4d185ffa795a57d4e65b14"
    rows = json.loads((root/"freeze.json").read_bytes())["rows"]
    pairs = [(i,j) for order in (0,1) for field in ("hour","minute")
             for i,j in s.contrasts(rows,"label",field,order) if i < j]
    return [rows[k] for pair in pairs for k in pair]


def source():
    return {**s.sources(), **{k:s.digest(HERE/k) for k in ("paths.c","paths.py","PATHS.md")}}


def score(rows, data):
    assert len(data) == 71*len(rows)
    for i,x in enumerate(rows):
        assert data[i] == [i,i,0,"n",x["ids"],[]]
        for k, r in enumerate(data[len(rows)+70*i:len(rows)+70*i+70]):
            assert r[:4] == [i,i^1,min(k,63),"k" if k < 64 else "valxcp"[k-64]]
            assert r[4][-1] == 7 and 7 not in r[4][:-1]
            if not k:
                assert r[4] == x["ids"] and len(r[5]) == 6
    for field in ("hour","minute"):
        ids = [i for i,r in enumerate(rows) if r["field"] == field]
        def get(i,k):
            return data[len(rows)+70*i+k]
        changes = Counter(str(get(i,0)[5]) for i in ids)
        good = [i for i in ids if all(rows[j]["goal"] == rows[j]["ids"][rows[j]["cut"]] for j in (i,i^1))]
        same = [i for i in ids if rows[i]["ids"] == rows[i^1]["ids"]]
        assert len(good)+len(same) == len(ids)
        print(field,len(good),"eligible directions,",len(same),"unchanged; different key/value rows",changes)
        counts = []
        for k in range(70):
            transferred = [i for i in good if get(i,k)[4] == rows[i^1]["ids"]]
            pairs = sum(i%2 == 0 and i+1 in transferred for i in transferred)
            disrupted = sum(get(i,k)[4] != rows[i]["ids"] for i in same)
            counts.append((pairs,len(transferred),disrupted))
        best = max(x[0] for x in counts[:64])
        best_masks = [i for i,m in enumerate(counts[:64]) if m[0] == best]
        size = min(bin(i).count("1") for i in best_masks)
        print("best pair count",best,"smallest masks",[(i,counts[i]) for i in best_masks if bin(i).count("1")==size])
        print("singleton", [counts[1<<j] for j in range(6)])
        print("all minus one", [counts[63-(1<<j)] for j in range(6)])
        print("all",dict(zip("kvalxcp",counts[63:])))


if __name__ == "__main__":
    assert __debug__
    action, path, *args = sys.argv[1:]
    out = Path(path).resolve()
    if action != "check":
        lab = Path(args[0]).resolve()
        inputs = dict(source=source(), rows=plan(), build={**s.build(lab),
                      **{n:s.digest(lab/n) for n in ("paths","paths-san")}})
    if action == "freeze":
        out.mkdir(parents=True)
        s.save(out/"freeze.json", dict(inputs,utc=datetime.now(timezone.utc).isoformat()))
        print(s.digest(out/"freeze.json"))
    else:
        meta = json.loads((out/"freeze.json").read_bytes())
        assert meta["source"] == source() and meta["rows"] == plan()
        if action == "run":
            assert dict(inputs,utc=meta["utc"]) == meta
            for name, n in (("paths-san",2), ("paths",64)):
                payload = str(n)+"\n"+"".join(map(s.line,meta["rows"][:n]))
                with (out/(name+".jsonl")).open("x") as record, (lab/(name+".log")).open("x") as log:
                    sp.run([lab/name,lab/s.GEN],input=payload,text=True,stdout=record,stderr=log,check=True)
            assert meta["source"] == source()
            s.save(out/"records.lock",{p.name:s.digest(p) for p in out.iterdir()})
        else:
            assert action == "check"
        assert json.loads((out/"records.lock").read_bytes()) == {p.name:s.digest(p) for p in out.iterdir() if p.name!="records.lock"}
        main, san = [list(map(json.loads,(out/(n+".jsonl")).read_bytes().splitlines())) for n in ("paths","paths-san")]
        assert san == main[:2]+main[64:204]
        score(meta["rows"],main)
