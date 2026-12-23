"""Freeze the clock pairs, drive the read interventions, replay the analysis."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/"build/cog-to-cogs/challenge"
GEN = "LFM2-350M-Q4_0.gguf"
BLOCKS = [2, 5, 8, 10, 12, 14]
MODEL = "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, separators=(",", ":"), sort_keys=True)
        print(file=f)


def inputs():
    result = []
    for entry in map(json.loads, (OLD/"cases.jsonl").read_bytes().splitlines()):
        if entry["platform"] != "host" or entry["form"] not in ("base", "shared"):
            continue
        hour = entry["form"] == "shared"
        for bus in range(2):
            t, a, r, s = entry["bits"]
            src = OLD/f"host/{entry['j']}-{bus}.json"
            row = json.loads(src.read_bytes())[0]
            cut, low, high = (5, 1443, 1417) if hour else (7, 6135, 5489)
            ids = row["ids"]
            assert len(row["prompt"]) == 113 and len(ids) == 10 and ids[-1] == 7
            assert ids[cut] in (low, high)
            goal = [low, high][t ^ bus]
            assert (goal == ids[cut]) == (entry["grades"]["time_"+"KM"[bus]] == "S")
            result.append(dict(field="hour" if hour else "minute", bits=[t,a,r,s,bus],
                               prompt=row["prompt"], ids=ids, cut=cut, low=low, high=high, goal=goal,
                               source=src.name, sha=digest(src), docs=entry["docs"]))
    assert len(result) == 64
    return sorted(result, key=lambda c: (c["field"], c["bits"]))


def sources():
    return {p.name: digest(p) for p in (HERE/"read.c", HERE/"PROTOCOL.md", HERE/"study.py")}


def build(lab):
    files = [lab/GEN, lab/"read", lab/"check", *(lab/"host/bin").glob("*.0.dylib")]
    assert len(files) >= 7 and digest(lab/GEN) == MODEL
    return {str(p.relative_to(lab)): digest(p) for p in files}


def contrasts(rows, kind, field, order):
    for i, x in enumerate(rows):
        t, a, r, s, bus = x["bits"]
        if x["field"] != field or r != order:
            continue
        bits = {"label": [1-t,a,r,1-s,bus], "value": [1-t,a,r,s,bus],
                "ask": [t,a,r,s,1-bus]}[kind]
        j, = (k for k, y in enumerate(rows) if y["field"] == field and y["bits"] == bits)
        y = rows[j]
        pos = 75 if field == "hour" else 77
        assert [k for k, (u,v) in enumerate(zip(x["prompt"], y["prompt"])) if u != v] == {
            "label": [71,79], "value": [pos,pos+7], "ask": [95]}[kind]
        assert x["goal"] != y["goal"]
        yield i, j


def line(c):
    return " ".join(map(str, [c["cut"], c["low"], c["high"], *c["prompt"], *c["ids"]]))+"\n"


def collect(rows, exchange, dump):
    baseline = {}
    for i, c in enumerate(rows):
        baseline[i] = exchange(i,i,-1,0,"n")
        assert baseline[i] == exchange(i,i,-1,0,"r")
        assert baseline[i][2] == c["ids"][c["cut"]:]

    def delta(i, res):
        sign = 1 if rows[i]["goal"] == rows[i]["low"] else -1
        return sign*((res[1]-res[0])-(baseline[i][1]-baseline[i][0]))

    for field in ("hour", "minute"):
        train = list(contrasts(rows, "label", field, 0))
        assert len(train) == 16

        def rank(layer, h, mode):
            return statistics.mean(delta(i, exchange(i,j,layer,h,mode)) for i,j in train)

        scores = [rank(b,0,"b") for b in range(6)]
        layer = scores.index(max(scores))
        heads = [rank(layer,h,"h") for h in range(16)]
        h = heads.index(max(heads))
        print(field, "block", BLOCKS[layer], "head", h, "block shifts", scores, "head shifts", heads, flush=True)
        for i,c in enumerate(rows):
            if c["field"] == field:
                dump(i,layer,h)
        for kind in ("label", "value", "ask"):
            for order in (0,1):
                summary = {op: Counter() for op in "bhakvqclxw"}
                for i,j in contrasts(rows,kind,field,order):
                    eligible = all(rows[k]["goal"] == baseline[k][2][0] for k in (i,j))
                    direct = None
                    for op in summary:
                        res = exchange(i,j,layer,h,op)
                        if op == "h":
                            direct = res
                        if op == "a":
                            assert res == direct
                        counts = summary[op]
                        counts["shift"] += delta(i,res) > 0
                        counts["change"] += res[2][0] != baseline[i][2][0]
                        counts["other"] += res[2][0] not in (rows[i]["low"], rows[i]["high"])
                        counts["eligible"] += eligible
                        counts["transfer"] += eligible and res[2] == baseline[j][2]
                print(field,kind,order, {k:list(v.values()) for k,v in summary.items()}, flush=True)


def drive(out, lab, rows, san):
    name = "san" if san else "main"
    with (out/(name+".jsonl")).open("x") as record, (lab/(out.name+"-"+name+".log")).open("x") as log:
        p = sp.Popen([lab/("check" if san else "read"), lab/GEN, out/(name+".bin")],
                     text=True, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log)
        try:
            def exchange(i,j,b,h,op):
                if op not in "nr":
                    print(i,j,b,h,op,file=p.stdin,flush=True)
                s = p.stdout.readline()
                assert s, (p.poll(), log.name)
                data = json.loads(s)
                assert data[:5] == [i,j,b,h,op] and data[-1][-1] == 7
                record.write(s)
                return data[5:]

            def dump(i,b,h):
                print(i,i,b,h,"d",file=p.stdin,flush=True)

            if san:
                rows = rows[:2]
            print(len(rows),file=p.stdin)
            p.stdin.write("".join(map(line,rows)))
            p.stdin.flush()
            if san:
                for i in range(2):
                    assert exchange(i,i,-1,0,"n") == exchange(i,i,-1,0,"r")
                for i in range(2):
                    for b in range(6):
                        for op in "bhakvqclxw":
                            exchange(i,1-i,b,b,op)
                    dump(i,0,0)
            else:
                collect(rows,exchange,dump)
            p.stdin.close()
            assert not p.stdout.read() and p.wait() == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()


def replay(out, rows):
    data = iter(map(json.loads,(out/"main.jsonl").read_bytes().splitlines()))
    def exchange(i,j,b,h,op):
        row = next(data)
        assert row[:5] == [i,j,b,h,op] and row[-1][-1] == 7 and 7 not in row[-1][:-1]
        return row[5:]
    collect(rows,exchange,lambda *args: None)
    assert not list(data)
    assert (out/"main.bin").stat().st_size == sum((113+c["cut"]+2)*256 for c in rows)
    san = list(map(json.loads,(out/"san.jsonl").read_bytes().splitlines()))
    assert len(san) == 124 and san[:4] == list(map(json.loads,(out/"main.jsonl").read_bytes().splitlines()[:4]))
    print("Raw control and replay checks passed")


if __name__ == "__main__":
    assert __debug__
    action, path, *args = sys.argv[1:]
    out = Path(path).resolve()
    if action != "check":
        lab = Path(args[0]).resolve()
    if action == "freeze":
        out.mkdir(parents=True)
        rev = sp.check_output(["git","-C",ROOT/"research/llama.cpp","rev-parse","HEAD"], text=True).strip()
        assert rev == "2cce9fddb7064da34bf69a8539cebd8032713011"
        save(out/"freeze.json", dict(utc=datetime.now(timezone.utc).isoformat(), source=sources(),
                                     model=MODEL, llama=rev, build=build(lab), rows=inputs()))
        print(digest(out/"freeze.json"))
    else:
        meta = json.loads((out/"freeze.json").read_bytes())
        assert meta["source"] == sources() and meta["model"] == MODEL
        if action == "run":
            assert meta["rows"] == inputs() and meta["build"] == build(lab)
            drive(out,lab,meta["rows"],True)
            drive(out,lab,meta["rows"],False)
            assert meta["build"] == build(lab) and meta["source"] == sources()
            save(out/"records.lock",{f.name:digest(f) for f in out.iterdir()})
        else:
            assert action == "check"
        assert {f.name:digest(f) for f in out.iterdir() if f.name != "records.lock"} == json.loads((out/"records.lock").read_bytes())
        replay(out,meta["rows"])
