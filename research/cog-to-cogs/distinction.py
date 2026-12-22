"""Relational observer and full-score replay on the historical one-token failures."""
import argparse
from array import array
from collections import Counter
from itertools import accumulate, combinations, product
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time
import zipfile

from fact_study import now, save, reviews
import manifold as m
import natural
import relation
from replay import floats
import study
from study import HERE, GEN, sha

ARCHIVE = "e1274d509d376782f95e6e8c90bc6fae6b48ab1cda764cf7289be631c8a87c54"
EXTRAS = ("DISTINCTION.md", "relation.py", "distinction.py", "distinction.c", "distinction.mk",
          "distinction_layers.c", "probe.c", "natural.jsonl")
FAMILIES = {"tour": (58, 19, ("English", "Welsh")), "bus": (70, 8, ("Knoll", "Moss"))}
load = m.load


def cases():
    prev = list(map(json.loads, (HERE/"natural.jsonl").read_bytes().splitlines()))
    rows = []
    for family, (old, _, _) in FAMILIES.items():
        for j in range(10):
            values = (10+2*j, 11+2*j) if family == "tour" else (5+j, 25-j)
            for value in values:
                docs = prev[old]["docs"].copy()
                docs[0] = docs[0].replace("14 June", f"{value} June") if family == "tour" else \
                    docs[0].replace("09:05", f"09:{value:02d}")
                original = next((i for i in (old, old+1) if prev[i]["docs"] == docs), None)
                rows.append(dict(i=len(rows), family=family, value=value, original=original,
                                 question=prev[old]["question"], docs=docs))
    assert len({tuple(c["docs"]) for c in rows}) == len(rows) == 40
    assert sum(c["original"] is not None for c in rows) == 4
    return rows


def contrasts():
    for start in (0, 20):
        for j in range(start, start+20, 2):
            yield j, j+1, True
        for j in range(start, start+20, 4):
            yield j, j+2, False
            yield j+1, j+3, False


def compare(a, b, flip, names):
    return dict(literal=relation.compare(a, b, flip), decision=relation.compare(
        relation.decision(a, names), relation.decision(b, names), flip))


def transfer(rows):
    """Use only recorded text and the predeclared invariance/change contract."""
    assert len(rows) == 120
    return [dict(a=i, b=i+k, flip=k==2, literal=relation.compare(rows[i], rows[i+k], k==2))
            for i in range(0, 120, 4) for k in (1, 2)]


def fixed(out):
    design, files = m.inputs()
    files.update({s:sha(HERE/s) for s in EXTRAS})
    return dict(sources=files, design=design, cases=cases(), pairs=list(map(list,contrasts())),
                previous=sha(out/"previous.json"), archive=ARCHIVE,
                order=[i%2 for i in range(40)], transfer=sha(out/"transfer.json"))


def tools(binaries, data, libs):
    result = m.fingerprints(binaries, data, libs)
    result["tools"].update({s:sha(binaries/s) for s in ("cog-distinction", "cog-layers")})
    return result


def freeze(out, binaries, data, libs, archive, other):
    assert sha(archive) == ARCHIVE
    with zipfile.ZipFile(archive) as z:
        old = {str(i):json.loads(z.read(f"moltar-natural/build/cog-to-cogs/natural/study/mixed/{i}/inspect.json"))
               for i in (58,59,70,71)}
    assert sha(other/"freeze.json") == "bd598a042ed0b2151f85b86382c43526fb0ed3b4559d6a8cc4927c75f2c2051a"
    assert m.observation_hashes(other) == load(other/"observations.json")
    drafts = [load(other/"runs"/str(i)/"cli.json")["stdout"].removesuffix("\n") for i in range(120)]
    out.mkdir(mode=0o700,parents=True)
    (out/"reviews").mkdir()
    save(out/"previous.json",old)
    save(out/"transfer.json",dict(freeze=sha(other/"freeze.json"), observations=sha(other/"observations.json"),
                                  drafts=drafts, records=transfer(drafts)))
    save(out/"freeze.json",dict(utc=now(),byteorder=sys.byteorder, **fixed(out), **tools(binaries,data,libs)))
    print("Frozen", sha(out/"freeze.json"))


def audit(c, trace, old):
    assert [r["inspect"] for r in trace] == [c["i"]%2, 1-c["i"]%2]
    plain, scan = sorted(trace, key=lambda r:r["inspect"])
    assert not plain["probabilities"] and not plain["scan_ns"]
    assert plain["native_ns"] > 0 and 0 < scan["scan_ns"] < scan["native_ns"]
    for k in plain.keys() | scan.keys():
        if k not in ("inspect","native_ns","scan_ns","probabilities"):
            assert scan[k] == plain[k]
    assert scan["passages"] == [1,0] and scan["view"] == 0
    assert len(scan["probabilities"]) == len(scan["ids"]) == len(scan["pieces"])+1
    assert all(0 < p <= 1 for p in scan["probabilities"])
    assert "".join(scan["pieces"]) == scan["draft_hex"]
    raw = dict(scan, ends=list(accumulate(len(s)//2 for s in scan["pieces"])))
    draft = natural.raw_case(c, raw)
    index, k, _ = FAMILIES[c["family"]]
    anchor = old[str(index)]
    if c["original"] is not None:
        prev = old[str(c["original"])]
        assert all(prev[key] == raw[key] for key in (*natural.FIELDS,"snapshot"))
    assert len(raw["prompt"]) == len(anchor["prompt"])
    assert study.text(raw) == study.text(anchor).replace(
        ("Today is 14 June." if index==58 else "On today's schedule K leaves at 09:15 and M at 09:05."),
        c["docs"][0])
    prefix = anchor["ids"][:k]
    line = " ".join(map(str,[len(raw["prompt"]),k,*raw["prompt"],*prefix]))
    return draft, raw, prefix, line


def readings(out):
    old = load(out/"previous.json")
    rows = [audit(c,load(out/f"{c['i']}.json"),old) for c in cases()]
    for start in (0,20):
        for (_,a,_,_),(_,b,_,_) in combinations(rows[start:start+20],2):
            assert sum(x!=y for x,y in zip(a["prompt"],b["prompt"])) == 1
    return rows


def observed(out):
    names = ["freeze.json","shapes.json","pieces.json","input.txt","logits.f32","layers.f32","cost.json"]
    return {n:sha(out/n) for n in names+[f"{i}.json" for i in range(40)]}


def collect(out, binaries, data, libs):
    meta = load(out/"freeze.json")
    expected = dict(**fixed(out), **tools(binaries,data,libs))
    assert all(meta[k] == v for k,v in expected.items())
    env = natural.settings(binaries,out)
    for c in cases():
        with tempfile.TemporaryDirectory(dir=out) as d:
            result = study.run([binaries/"cog-distinction", data/GEN, c["question"], *c["docs"][::-1],
                                d, str(c["i"]%2)],env)
            trace = list(map(json.loads,result.splitlines()))
            for r in trace:
                r["snapshot"] = (Path(d)/f"{r['inspect']}.v3").read_bytes().hex()
            save(out/f"{c['i']}.json",trace)
    rows = readings(out)
    payload = "".join(r[3]+"\n" for r in rows).encode()
    with (out/"input.txt").open("xb") as f:
        f.write(payload)
    cmd = [binaries/"cog-layers",data/GEN]
    shapes = study.run(cmd+[out/"logits.f32",out/"layers.f32"],env,payload)
    save(out/"shapes.json",json.loads(shapes))
    pieces = {}
    for _,_,options in FAMILIES.values():
        for word in options:
            pieces[word] = list(map(int,study.run(cmd+["--tokenize"," "+word],env).split()))
    save(out/"pieces.json",pieces)
    calls = [(rows[a][0],rows[b][0],flip,FAMILIES[meta["cases"][a]["family"]][2]) for a,b,flip in contrasts()]
    checks = [compare(*args) for args in calls]
    costs = []
    for j in range(10):
        for i in range(40)[::-1 if j%2 else 1]:
            start = time.perf_counter_ns()
            result = compare(*calls[i])
            elapsed = time.perf_counter_ns()-start
            assert checks[i] == result
            costs.append([i,elapsed])
    save(out/"cost.json",costs)
    assert expected == dict(**fixed(out), **tools(binaries,data,libs))
    save(out/"observations.json",observed(out))
    print("Observed",sha(out/"observations.json"))
    replay(out)


def orientation(vectors, baseline=False):
    diff = [[x-y for x,y in zip(a,b)] for a,b in zip(vectors[::2],vectors[1::2])]
    assert len(diff)==10
    gram = [[math.fsum(x*y for x,y in zip(a,b)) if j!=i else 0.
             for j,b in enumerate(diff)] for i,a in enumerate(diff)]
    def margins(signs):
        return [s*math.fsum(t*v for t,v in zip(signs,row)) for s,row in zip(signs,gram)]
    values = margins([1]*10)
    result = dict(positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),ties=values.count(0))
    if baseline:
        counts = [sum(v>0 for v in margins([1,*signs])) for signs in product((1,-1),repeat=9)]
        result["at_least"] = sum(n>=result["positive"] for n in counts)
    return result


def evaluate(pairs, grades, name):
    counts = Counter()
    for r in pairs:
        passes = sum(grades[i]=="S" for i in (r["a"],r["b"]))
        flag = r[name]
        counts[("consistent" if flag=="consistent" else "defer" if flag=="defer" else "flag",passes)] += 1
    return {k:[counts[k,n] for n in (0,1,2)] for k in ("flag","consistent","defer")}


def analysis(out, rows, ledger, byteorder):
    assert load(out/"shapes.json") == dict(vocab=65536,width=1024,layers=16,rows=40)
    lookup = load(out/"pieces.json")
    replay, vecs, prob = [], [], []
    with (out/"logits.f32").open("rb") as f, (out/"layers.f32").open("rb") as g:
        for c, (_,r,prefix,_) in zip(ledger,rows):
            logits = floats(f,65536,byteorder)
            vecs.append([floats(g,1024,byteorder) for _ in range(17)]+[logits])
            winner = logits.index(max(logits))
            rival = max((v,-j) for j,v in enumerate(logits) if j!=winner)
            weights = [math.exp(x-logits[winner]) for x in logits]
            z = math.fsum(weights)
            prob.append(array("d",(x/z for x in weights)))
            k = len(prefix)
            same = r["ids"][:k]==prefix
            if same:
                assert winner == r["ids"][k] and math.isclose(1/z,r["probabilities"][k],rel_tol=1e-10)
            named = {}
            for word in FAMILIES[c["family"]][2]:
                token = lookup[word][0]
                named[word] = dict(id=token,logit=logits[token],rank=1+sum(x>logits[token] for x in logits))
            if c["original"] is not None:
                assert winner == named["Welsh" if c["family"]=="tour" else "Knoll"]["id"]
            replay.append(dict(same=same,winner=winner,logit=logits[winner],probability=1/z,
                               runner=-rival[1],runner_score=rival[0],options=named))
        assert not f.read(1) and not g.read(1)
    pairs = []
    for a,b,flip in contrasts():
        left,right = ledger[a],ledger[b]
        names = FAMILIES[left["family"]][2]
        pairs.append(dict(a=a,b=b,flip=flip,family=left["family"],
                          fresh=left["original"] is right["original"] is None,
                          different=[x.tobytes()!=y.tobytes() for x,y in zip(vecs[a],vecs[b])],
                          winner_changed=replay[a]["winner"]!=replay[b]["winner"],
                          tv=math.fsum(abs(x-y) for x,y in zip(prob[a],prob[b]))/2,
                          **compare(left["draft"],right["draft"],flip,names)))
    result = {}
    grades = [c["grade"] for c in ledger]
    for j,family in enumerate(FAMILIES):
        subset = [p for p in pairs if p["family"]==family]
        summary = {}
        for label,part in (("all",subset),("fresh",[p for p in subset if p["fresh"]]),
                           ("switch",subset[:10]),("same",subset[10:])):
            summary[label] = dict(n=len(part), tv=median(p["tv"] for p in part),
                                  winner_changes=sum(p["winner_changed"] for p in part),
                                  **{k:evaluate(part,grades,k) for k in ("literal","decision")})
        summary["directions"] = [orientation(col,i>=16) for i,col in enumerate(zip(*vecs[20*j:20*j+20]))]
        result[family] = summary
    return dict(families=result, replay=replay, contrasts=pairs)


def replay(out,lock=False):
    stamp = load(out/"freeze.json")
    assert all(stamp[k]==v for k,v in fixed(out).items()) and observed(out)==load(out/"observations.json")
    rows = readings(out)
    assert (out/"input.txt").read_text().splitlines()==[r[3] for r in rows]
    sheet = dict(natural.sheet_key(c,r[0]) for c,r in zip(cases(),rows))
    assert len(sheet)==40
    marks = reviews(out,[dict(sorted(sheet.items()))],lock)
    if marks is None:
        return
    prior = list(map(json.loads,(HERE/"natural.jsonl").read_bytes().splitlines()))
    ledger = []
    for c,(draft,r,_,_) in zip(cases(),rows):
        key = natural.sheet_key(c,draft)[0]
        if c["original"] is not None:
            assert marks[key]==prior[c["original"]]["grades"]["model"]
        assert marks[key] in ("S","M","C","C!")
        ledger.append(dict(**c,key=key,grade=marks[key],draft=draft,tokens=len(r["pieces"]),
                           decision=relation.decision(draft,FAMILIES[c["family"]][2])))
    info = analysis(out,rows,ledger,stamp["byteorder"])
    costs = load(out/"cost.json")
    assert [i for i,t in costs if t>0]==[i for j in range(10) for i in range(40)[::-1 if j%2 else 1]]
    info["cost_ns"] = dict(observer=median(t for i,t in costs),
                           native=median(r["native_ns"] for i in range(40) for r in load(out/f"{i}.json") if not r["inspect"]))
    other = load(out/"transfer.json")
    assert other["records"]==transfer(other["drafts"])
    text = "".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in ledger).encode()
    if lock:
        save(out/"results.json",info)
        with (out/"distinction.jsonl").open("xb") as f:
            f.write(text)
    assert info==load(out/"results.json") and text==(out/"distinction.jsonl").read_bytes()
    print("PASS: exact four historical controls, 40 paired free turns and 40 callback-neutral replays")


def check_transfer(out,other,lock=False):
    frozen = load(out/"transfer.json")
    assert sha(other/"freeze.json")==frozen["freeze"] and sha(other/"observations.json")==frozen["observations"]
    ledger = list(map(json.loads,(other/"manifold.jsonl").read_bytes().splitlines()))
    assert [r["draft"] for r in ledger]==frozen["drafts"]
    assert transfer(frozen["drafts"])==frozen["records"]
    results = {name:evaluate([r for r in frozen["records"] if r["flip"]==change],
                             [r["grade"] for r in ledger],"literal") for name,change in (("nuisance",False),("change",True))}
    if lock:
        save(out/"transfer-results.json",results)
    assert results==load(out/"transfer-results.json")
    print(results)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","collect","lock","replay"))
    p.add_argument("out",type=Path)
    for k in ("bin","data","libs","archive","other"):
        p.add_argument("--"+k,type=Path)
    a = p.parse_args()
    out = a.out.resolve()
    if a.mode in ("freeze","collect"):
        if not (a.bin and a.data and a.libs):
            p.error("Supply --bin, --data, --libs")
        args = out,a.bin.resolve(),a.data.resolve(),a.libs.resolve()
        if a.mode=="freeze":
            if not (a.archive and a.other):
                p.error("Supply --archive and --other")
            freeze(*args,a.archive,a.other)
        else:
            collect(*args)
    else:
        replay(out,a.mode=="lock")
        if a.other:
            check_transfer(out,a.other,a.mode=="lock")
