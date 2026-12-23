"""Study 26. Assemble exact inputs before reading study 24 generations."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import challenge as c
from challenge import p, turns
import splices

IDS = {"16": 1443, "17": 1417, "03": 6135, "57": 5489}


def templates(root):
    parent = root.parent / "relations"
    assert p.sha(parent / "turns.jsonl") == "0f08eb8d1c089e7f904d2e9474e72a57fa608d6071bf87322a4c1f906d05f3d6"
    data = {}
    for x in map(json.loads, (parent / "turns.jsonl").read_bytes().splitlines()):
        if x["bits"][:4] == [0, 0, 1, 1] and not x["bits"][-1] and x["task"].startswith("time_"):
            r, s = x["bits"][4:6]
            ids = p.read(parent / f"raw/{x['i']}.json")[0]["prompt"]
            assert len(ids) == 113 and [ids[i] for i in (75, 77, 82, 84)] == [4905, (4528, 1826)[s],
                                                                          4905, (1826, 4528)[s]]
            data[f"{r}{s}{x['task'][-1]}"] = ids
    assert len(data) == 8
    return data


def plan(base):
    index = {(x["form"], *x["bits"]): (j, x) for j, x in enumerate(c.cases())}
    cases, lines = [], []
    for edit, r, s, moving, fixed in product(("minute", "hour"), range(2), range(2), range(2), range(2)):
        bus, query = "KM"[moving], "KM"[moving ^ fixed]
        config = ((("shared", moving), ("carry", moving)) if edit == "minute" else
                  (("base", moving), ("carry", 1-moving)))
        pair, prompts = [], []
        for form, t in config:
            j, setup = index[form, t, 1, r, s]
            pair.append(j)
            ids = base[f"{r}{s}{query}"].copy()
            for pos, clock in zip((75, 82), re.findall(r"\d\d:\d\d", setup["docs"][1])):
                ids[pos], ids[pos+2] = [IDS[x] for x in clock.split(":")]
            prompts.append(ids)
        a, b = prompts
        offset, = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert offset == (77 if edit == "minute" else 75) + 7*(moving ^ s)
        cases.append(dict(edit=edit, r=r, s=s, bus=bus, query=query, idx=pair, offset=offset))
        lines.append(" ".join(map(str, [len(a), offset, *a, *b])) + "\n")
    assert len(cases) == len(set(lines)) == 32
    return cases, "".join(lines).encode()


def spec(root, base, lab):
    meta = c.check(root)
    cases, payload = plan(base)
    files = [HERE / "ROWS.md", HERE / "rows.py", c.REL / "splice.c", c.REL / "tools.mk", c.REL / "splices.py"]
    result = dict(parent=p.sha(root / "freeze.json"), source=turns.sources(files), templates=base,
                  cases=cases, payload=sha256(payload).hexdigest())
    if lab:
        assert turns.build(lab) == meta["build"]["host"]
        result["tools"] = {n: p.sha(lab / n / "splice") for n in ("bin", "san")}
    return result, payload


def freeze(root, lab):
    out = root / "rows"
    meta, raw = spec(root, templates(root), lab)
    out.mkdir()
    (out / "input.txt").write_bytes(raw)
    p.save(out / "freeze.json", dict(utc=p.now(), **meta))
    print("Frozen 32 paired interventions", p.sha(out / "freeze.json"))


def check(root, lab=None):
    out = root / "rows"
    lock = p.read(out / "freeze.json")
    meta, raw = spec(root, lock["templates"], lab)
    assert all(lock[k] == v for k, v in meta.items()) and (out / "input.txt").read_bytes() == raw
    return lock["cases"], raw


def collect(root, lab):
    out = root / "rows"
    cases, raw = check(root, lab)
    hashes = {}
    for tool, name, length in (("san", "san", 2), ("bin", "main", len(cases))):
        path = out / (name + ".f32")
        src = b"".join(raw.splitlines(keepends=True)[:length])
        block = p.execute([lab / tool / "splice", lab / p.GEN, path], src)
        with path.with_suffix(".jsonl").open("xb") as f:
            f.write(block)
        for ext in (".f32", ".jsonl"):
            f = path.with_suffix(ext)
            hashes[f.name] = p.sha(f)
    check(root, lab)
    p.save(out / "capture.json", hashes)
    print("Recorded 32 intervention sets and two sanitized repeats")


def clock(text):
    values = set(re.findall(r"\b\d\d:\d\d\b", text))
    return values.pop() if len(values) == 1 else None


def summarize(rows):
    groups = {}
    for x in rows:
        g = groups.setdefault(x["edit"] + ("_fixed" if x["bus"] != x["query"] else "_changed"), Counter())
        good = x["grades"].count("S")
        eligible = good == 2 and not x["same"]
        g["pairs"] += 1
        g[f"supported_{good}"] += 1
        g["eligible"] += eligible
        g["transfer"] += eligible and x["transfers"]
        g["control"] += eligible and 0 in x["controls"]
        g["clock_control"] += eligible and x["clock_control"]
        g["distinct"] += not x["same"]
        g["new_masks"] += x["other"]
        g["absent_clock_masks"] += x["absent"]
        if not x["same"]:
            g["minimum_" + str(bin(x["minimum"][0]).count("1"))] += 1
        for i, count in enumerate(x["changes"]):
            g[f"row_{i}"] += count
    return {k: dict(v) for k, v in groups.items()}


def replay(root, write):
    out = root / "rows"
    cases, raw = check(root)
    for f, h in p.read(out / "capture.json").items():
        assert p.sha(out / f) == h
    main = list(map(json.loads, (out / "main.jsonl").read_bytes().splitlines()))
    san = list(map(json.loads, (out / "san.jsonl").read_bytes().splitlines()))
    spans = (out / "main.f32").read_bytes()
    assert len(main) == 32*38 and len(san) == 2*38 and len(spans) == 32*splices.SPAN
    assert spans[:2*splices.SPAN] == (out / "san.f32").read_bytes()
    assert all(dict(x, ns=y["ns"]) == y for x, y in zip(main, san))
    records = {r["j"]: r for r in map(json.loads, (root / "cases.jsonl").read_bytes().splitlines())
               if r["platform"] == "host"}
    rows = []
    for k, (case, line) in enumerate(zip(cases, raw.splitlines())):
        n, off, *both = map(int, line.split())
        block = main[38*k:38*(k+1)]
        cube = splices.checked(block)
        task = "time_" + case["query"]
        span = spans[k*splices.SPAN:(k+1)*splices.SPAN]
        assert off == case["offset"] and len(both) == 2*n
        assert all(span[i:i+4096] != span[i+20480:i+24576] for i in range(0, 20480, 4096))
        allowed, grades = set(), []
        for side, j in enumerate(case["idx"]):
            x = records[j]
            obs = p.read(root / f"host/{j}-{'KM'.index(case['query'])}.json")[0]
            assert both[n*side:n*(side+1)] == obs["prompt"]
            assert block[side]["ids"] == obs["ids"] and block[side]["text"] == obs["draft_hex"]
            assert bytes.fromhex(obs["draft_hex"]).decode() == x["replies"][task]
            allowed.update(x["clocks"])
            grades.append(x["grades"][task])
        ids = [tuple(x["ids"]) for x in cube]
        replies = {tuple(x["ids"]): bytes.fromhex(x["text"]).decode() for x in cube}
        seq = [list(replies).index(i) for i in ids]
        fields = [clock(replies[i]) for i in ids]
        full = None not in fields and fields[0] != fields[-1] and all(
            v == fields[31*(i % 2)] for i, v in enumerate(fields))
        absent = sum(bool(set(re.findall(r"\b\d\d:\d\d\b", replies[i])) - allowed) for i in ids)
        rows.append(dict(**case, grades=grades, span=sha256(span).hexdigest(), replies=list(replies.values()),
                         sequence=seq, clock_control=full, absent=absent, **splices.measure(ids)))
    data = b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in rows)
    if write:
        p.save(out / "summary.json", summarize(rows))
        with (out / "rows.jsonl").open("xb") as f:
            f.write(data)
    assert (out / "rows.jsonl").read_bytes() == data and p.read(out / "summary.json") == summarize(rows)
    print("PASS: 32 sets, 64 exact natural endpoints and sanitizer replay", sha256(data).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "summarize", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path)
    args = parser.parse_args()
    base = args.root.resolve()
    if args.mode in ("freeze", "collect"):
        (freeze if args.mode == "freeze" else collect)(base, args.lab.resolve())
    else:
        replay(base, args.mode == "summarize")
