"""Secondary, source-labeled diagnostic using the existing scratch generations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import manifold as m
from fact_study import now, reviews, save
from study import HERE, sha
from natural import sheet_key


def sources(out):
    return dict(main=sha(out/"freeze.json"), inputs={n: sha(HERE/n) for n in ("ISOLATION.md", "isolation.py")})


def bundles(out):
    raw = m.load(out/"freeze.json")
    assert all(raw[k] == v for k,v in m.check_design(out).items())
    assert m.observation_hashes(out) == m.load(out/"observations.json")
    main, extra, rows = {}, {}, []
    for c in raw["cases"]:
        (_, _, full, reverse, singles, _), trial, _ = m.audit(out/"runs"/str(c["i"]), c)
        candidates = {"ranked": full, "reversed": reverse}
        info = dict(i=c["i"], group=c["group"], state=c["state"])
        if c["group"] != "compose" and c["state"] in m.STATES[:3]:
            source_id = int(c["block"] % 4 in (1, 2))
            rank = trial["passages"].index(source_id)
            info["support_rank"] = rank
            candidates.update(only=singles[rank], first=reverse if rank else full, last=full if rank else reverse)
            info["match"] = {(True,True): "both", (False,False): "neither",
                             (False,True): "other", (True,False): "support"}[
                                 singles[rank] == full, singles[1-rank] == full]
        keys = {}
        for name, text in candidates.items():
            key, entry = sheet_key(c, text)
            keys[name] = key
            if name == "ranked":
                main[key] = entry
            elif key not in main:
                extra[key] = entry
        rows.append(dict(info, keys=keys))
    assert len(main) == 120 and not main.keys() & extra.keys()
    assert sum("only" in r["keys"] for r in rows) == 72
    return dict(sorted(main.items())), dict(sorted(extra.items())), rows


def counts(rows):
    arms = rows[0]["grades"]
    result = {}
    for name in arms:
        ok = [r["grades"][name] == "S" for r in rows]
        result[name] = dict(correct=sum(ok), grades=Counter(r["grades"][name] for r in rows))
        triples = {}
        for r, passed in zip(rows, ok):
            if r["state"] in m.STATES[:3]:
                triples.setdefault(r["i"]//4, []).append(passed)
        result[name]["triples"] = sum(len(t) == 3 and all(t) for t in triples.values())
    for a,b in (("ranked","reversed"), ("ranked","only"), ("first","last"), ("first","only"), ("last","only")):
        if b not in arms:
            continue
        result[f"{a}_to_{b}"] = Counter(
            ("pass" if r["grades"][a]=="S" else "fail")+"_"+("pass" if r["grades"][b]=="S" else "fail")
            for r in rows)
    return result


def analyze(rows, marks):
    for r in rows:
        r["grades"] = {k: marks[v] for k,v in r["keys"].items()}
    part = [r for r in rows if "only" in r["grades"]]
    same = {k: counts([r for r in part if r["match"] == k]) for k in sorted({r["match"] for r in part})}
    return dict(reversal=counts([dict(r, grades={k:r["grades"][k] for k in ("ranked","reversed")})
                                 for r in rows]),
                single=counts(part), rank=Counter(str(r["support_rank"]) for r in part),
                match=same, groups={g:counts([r for r in rows if r["group"] == g and r["state"] in m.STATES[:3]])
                                   for g in m.GROUPS},
                uncertain={s:counts([r for r in rows if r["state"] == s]) for s in m.STATES[-2:]},
                rows=rows)


def run(out, command):
    d = out/"isolation"
    stamp = sources(out)
    if command == "freeze":
        assert not (out/"reviews/1.lock").exists()
        d.mkdir()
        (d/"reviews").mkdir()
        save(d/"freeze.json", dict(utc=now(), **stamp))
        print("Diagnostic freeze", sha(d/"freeze.json"))
        return
    assert all(m.load(d/"freeze.json")[k] == v for k,v in stamp.items())
    primary, secondary, rows = bundles(out)
    if command == "open":
        assert not (d/"reviews/1.json").exists() and m.load(out/"reviews/1.json") == primary
        reviews(d,[secondary])
        return
    lock = command == "lock"
    first = reviews(out, [primary], lock)
    second = reviews(d, [secondary], lock)
    assert first and second and set(first.values()) | set(second.values()) <= {"S","M","C","C!"}
    result = analyze(rows, {**first, **second})
    if lock:
        save(d/"results.json", result)
    assert result == m.load(d/"results.json")
    print(json.dumps({k: v for k,v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze","open","lock","replay"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.out.resolve(), a.command)
