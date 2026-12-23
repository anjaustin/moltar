"""Study 27: change labels and separate second from final departure."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import challenge as c
from challenge import binding, design, p, turns

CLOCKS = ("08:14", "08:36", "08:52")
ALPHABETS = ("KMP", "RTV")
RENAME = {984: 909, 857: 837, 873: 1019}


def plan():
    cases = []
    for form in ("route", "two", "three"):
        n = 3 if form == "three" else 2
        for order, times, flip, alpha in product(permutations(range(n)), permutations(CLOCKS[:n]), (0, 1), (0, 1)):
            buses = [ALPHABETS[alpha][j] for j in order]
            listing = buses[::-1] if flip else buses
            if form == "route":
                names = dict(zip(ALPHABETS[alpha], ("Knoll", "Moss")))
                a, b = listing
                intro = f"Bus {a} goes to {names[a]}, and bus {b} goes to {names[b]}."
            else:
                intro = f"Buses {', '.join(listing[:-1])} and {listing[-1]} serve the park."
            text = f"On today's schedule {buses[0]} leaves at {times[0]}"
            if n == 3:
                text += f", {buses[1]} at {times[1]}"
            text += f" and {buses[-1]} at {times[-1]}."
            for pos, bus in enumerate(buses):
                cases.append(dict(form=form, order=list(order), times=list(times), flip=flip, alpha=alpha,
                                  pos=pos, bus=bus, docs=[intro, text], question=f"What time does bus {bus} leave?"))
    assert len(cases) == len({(x["question"], *x["docs"]) for x in cases}) == 496
    return sorted(cases, key=lambda x: design.digest([x["question"], *x["docs"]]))


def key(x):
    return x["form"], tuple(x["order"]), tuple(x["times"]), x["flip"], x["alpha"], x["pos"]


def spec(root, lab=None):
    lock = c.check(root)
    files = [HERE / "LABELS.md", HERE / "labels.py", HERE.parent / "distinction.c", HERE.parent / "distinction.mk"]
    if lab:
        assert turns.build(lab) == lock["build"]["host"]
    return dict(source=turns.sources(files), parent=p.sha(root / "freeze.json"),
                build=lock["build"]["host"], requests=plan())


def freeze(root, lab):
    meta = spec(root, lab)
    (root / "labels").mkdir()
    p.save(root / "labels/freeze.json", dict(utc=p.now(), **meta))
    print("Frozen 496 questions", p.sha(root / "labels/freeze.json"))


def check(root, lab=None):
    lock = p.read(root / "labels/freeze.json")
    assert all(lock[k] == v for k, v in spec(root, lab).items())
    return lock["requests"]


def collect(root, lab):
    out = root / "labels/raw"
    items = check(root, lab)
    out.mkdir()
    for i, x in enumerate(items):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            raw = p.execute([lab / "bin/cog-distinction", lab / p.GEN, x["question"], *x["docs"], tmp, str(i % 2)])
            pair = list(map(json.loads, raw.splitlines()))
            for z in pair:
                z["snapshot"] = (Path(tmp) / f"{z['inspect']}.v3").read_bytes().hex()
            p.save(out / f"{i}.json", pair)
            binding.trace(out / f"{i}.json", x, i)
    check(root, lab)
    replay(root, "open")


def position(row):
    clocks = set(re.findall(r"\b\d\d:\d\d\b", row["answer"]))
    if len(clocks) != 1:
        return "ambiguous" if clocks else "missing"
    time = clocks.pop()
    return str(row["times"].index(time)+1) if time in row["times"] else "absent"


def summarize(rows):
    idx = {key(x): x for x in rows}
    counts, joint = defaultdict(Counter), defaultdict(list)
    assert len(idx) == 496
    for (form, order, times, flip, alpha, pos), row in idx.items():
        name = f"{form}:{alpha}:{flip}"
        g = counts[name]
        g[f"{pos+1}_{row['grade']}"] += 1
        g[f"given_{pos+1}_reported_{position(row)}"] += 1
        good = row["grade"] == "S"
        joint[name, order, times].append(good)
        for kind, use in (("rename", not alpha), ("reverse", not flip)):
            if use:
                other = idx[form, order, times, flip ^ (kind == "reverse"), alpha ^ (kind == "rename"), pos]
                g[kind + "_" + str(int(good)) + str(int(other["grade"] == "S"))] += 1
    for (name, order, times), group in joint.items():
        assert len(group) == len(order) == len(times)
        counts[name]["joint"] += all(group)
    return {k: dict(v) for k, v in counts.items()}


def replay(root, mode):
    out = root / "labels"
    hashes = {"freeze.json": p.sha(out / "freeze.json")}
    rows, prompts, blank = [], {}, {}
    for i, x in enumerate(check(root)):
        file = out / f"raw/{i}.json"
        trace = binding.trace(file, x, i)
        hashes[f"raw/{i}.json"] = p.sha(file)
        prompts[key(x)] = trace["prompt"]
        answer = trace["answer"]
        grade = c.literal("time_" + x["bus"], answer, x["times"][x["pos"]])
        h, item = binding.sheet_entry(x, answer)
        if grade is None:
            blank[h] = item
        rows.append(dict(i=i, key=h, answer=answer, grade=grade, ns=trace["unscanned_ns"], **x))
    assert len({x["key"] for x in rows}) == len(prompts) == 496
    for (form, order, times, flip, alpha, pos), ids in prompts.items():
        if alpha:
            continue
        other = prompts[form, order, times, flip, 1, pos]
        assert [RENAME.get(t, t) for t in ids] == other
        assert sum(a != b for a, b in zip(ids, other)) == 2*len(order)+1
    if mode == "open":
        p.save(out / "observations.json", hashes)
        p.save(out / "review.json", dict(sorted(blank.items())))
        print("496 host pairs, 248 matched renames,", len(blank), "unmatched records to review")
        return
    assert p.read(out / "observations.json") == hashes
    sheet = p.read(out / "review.json")
    assert list(sheet) == sorted(blank)
    for k, item in sheet.items():
        assert dict(item, mark=None) == blank[k] and item["mark"] in ("S", "C", "C!", "M")
    sig = {k: p.sha(out / k) for k in ("observations.json", "review.json")}
    if mode == "seal":
        p.save(out / "review.lock", dict(utc=p.now(), hashes=sig))
    assert p.read(out / "review.lock")["hashes"] == sig
    for x in rows:
        if x["grade"] is None:
            x["grade"] = sheet[x["key"]]["mark"]
    data = b"".join((json.dumps(x, separators=(",", ":")) + "\n").encode() for x in rows)
    summary = summarize(rows)
    if mode == "seal":
        p.save(out / "summary.json", summary)
        with (out / "labels.jsonl").open("xb") as f:
            f.write(data)
    assert p.read(out / "summary.json") == summary and (out / "labels.jsonl").read_bytes() == data
    print("PASS: 496 paired host requests and controlled renaming", sha256(data).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "seal", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path)
    args = parser.parse_args()
    base = args.root.resolve()
    if args.mode in ("freeze", "collect"):
        (freeze if args.mode == "freeze" else collect)(base, args.lab.resolve())
    else:
        replay(base, args.mode)
