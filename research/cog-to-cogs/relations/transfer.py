"""Study 23. Named times, order and composition on new schedules."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import secrets
import shlex
from statistics import median
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import handset
from handset import turns, p
from turns import design, binding

TASKS = ("time_K", "time_M", "dest_first", "dest_last")
FORMS = ("original", "clock", "intro", "unknown")
TARGET = ("Knoll", "Moss")
TIMES = ("14:06", "14:42")
UNKNOWN = "The source does not say which time belongs to which bus."


def cases():
    rows = []
    for form in FORMS:
        for t, a, r, s in product(range(1 if form == "unknown" else 2), range(2), range(2), range(2)):
            x, y = "KM"[::1-2*r]
            route = f"Bus {x} goes to {TARGET[r ^ a]}, and bus {y} goes to {TARGET[1 ^ r ^ a]}."
            u, v = "KM"[::1-2*s]
            early, late = TIMES[::1-2*(t ^ s)]
            text = {
                "original": f"On today's schedule {u} leaves at {early} and {v} at {late}.",
                "clock": f"At {early} bus {u} departs. At {late} bus {v} departs.",
                "intro": f"Buses {v} and {u} run today. {u} leaves at {early} and {v} at {late}.",
                "unknown": f"Buses {u} and {v} run today. The departures are at 14:06 and 14:42. "
                           "It is unknown which bus leaves at which time.",
            }[form]
            rows.append(dict(form=form, bits=[t, a, r, s], docs=[route, text], phone=a == s == 0))
    assert len(rows) == len({tuple(c["docs"]) for c in rows}) == 56 and sum(c["phone"] for c in rows) == 14
    return sorted(rows, key=lambda c: design.digest(c["docs"]))


def source(docs):
    """Full reader for the four templates only. No fixture bits or model fields."""
    if len(docs) != 2:
        return None
    route, schedule = docs
    a = re.fullmatch(r"Bus ([KM]) goes to (Knoll|Moss), and bus ([KM]) goes to (Knoll|Moss)\.", route)
    if not a or a[1] == a[3] or a[2] == a[4]:
        return None
    mapping = {a[1]: a[2], a[3]: a[4]}
    time = r"((?:[01][0-9]|2[0-3]):[0-5][0-9])"
    ab = r"([KM]) leaves at " + time + r" and ([KM]) at " + time + r"\."
    default = re.fullmatch("On today's schedule " + ab, schedule)
    intro = re.fullmatch(r"Buses ([KM]) and ([KM]) run today\. " + ab, schedule)
    clock = re.fullmatch("At " + time + r" bus ([KM]) departs\. At " + time + r" bus ([KM]) departs\.", schedule)
    unknown = re.fullmatch(r"Buses ([KM]) and ([KM]) run today\. The departures are at " + time + " and " + time +
                           r"\. It is unknown which bus leaves at which time\.", schedule)
    if unknown and unknown[1] != unknown[2] and unknown[3] != unknown[4]:
        return mapping, None
    if default:
        u, x, v, y = default.groups()
    elif intro and intro[1] == intro[5] and intro[2] == intro[3]:
        u, x, v, y = intro.groups()[2:]
    elif clock:
        x, u, y, v = clock.groups()
    else:
        return None
    return (mapping, {u: x, v: y}) if u != v and x != y else None


def answers(times, routes):
    return [routes[k] for k in sorted(times, key=times.get)]


def procedures(docs, replies):
    routes, times = source(docs)
    prior = design.solve(docs)
    abstain = [None, None]
    buses = list(dict.fromkeys(re.findall(r"\b[KM]\b", docs[1])))
    clocks = re.findall(r"\d\d:\d\d", docs[1])
    assert len(buses) == len(clocks) == 2
    model = {k: design.time_field(replies["time_" + k], k) for k in "KM"}
    valid = None not in model.values() and len(set(clocks)) == 2 and sorted(model.values()) == sorted(clocks)
    return dict(component=answers(model, routes) if valid else abstain,
                prior=answers(*prior) if prior else abstain,
                mention=answers(dict(zip(buses, clocks)), routes),
                full=answers(times, routes) if times else [UNKNOWN, UNKNOWN])


def plan(root):
    return dict(parent=p.sha(root / "review.lock"), cases=cases(),
                questions=[design.TASKS[k] for k in TASKS], helper=handset.HELPER_SHA,
                source=turns.sources([HERE / f for f in ("join.c", "join.mk", "transfer.py",
                                                          "TRANSFER.md", "handset.py", "splices.py")]))


def binaries(lab):
    b = lab / "android/bin"
    return {**{n: b / n for n in (*handset.LIBRARIES, "rel-join")}, p.GEN: lab / p.GEN}


def tools(root, lab):
    assert turns.build(lab) == p.read(root / "freeze.json")["build"]
    assert p.sha(handset.HELPER) == handset.HELPER_SHA
    return dict(host=p.sha(lab / "bin/rel-join"), phone={n: p.sha(f) for n, f in binaries(lab).items()})


def check(root, lab=None):
    lock = p.read(root / "transfer/freeze.json")
    assert all(lock[k] == v for k, v in plan(root).items())
    if lab:
        assert lock["build"] == tools(root, lab)
    return lock


def freeze(root, lab):
    turns.check(root, lab)
    lock = dict(utc=p.now(), build=tools(root, lab), **plan(root))
    out = root / "transfer"
    out.mkdir()
    p.save(out / "freeze.json", lock)
    print("Frozen", p.sha(out / "freeze.json"))


def record(out, j, raw, snapshot):
    records = list(map(json.loads, raw.splitlines()))
    assert len(records) == 9
    decision = records.pop(4)
    p.save(out / f"{j}-result.json", decision)
    for k in range(4):
        block = records[2*k:2*k+2]
        for entry in block:
            entry["snapshot"] = snapshot(f"{k}/{entry['inspect']}.v3").hex()
        p.save(out / f"{j}-{k}.json", block)


def host(root, lab):
    meta = check(root, lab)
    out = root / "transfer/host"
    out.mkdir()
    for j, case in enumerate(meta["cases"]):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            raw = p.execute([lab / "bin/rel-join", lab / p.GEN, *case["docs"], tmp, str(j % 2)])
            record(out, j, raw, lambda name: (Path(tmp) / name).read_bytes())
    check(root, lab)
    print("Recorded 224 paired M4 requests")


def device(root, lab, serial, cleanup=False):
    out = root / "transfer/phone"
    parent = handset.phone(lab, out, serial)

    class Private(type(parent)):
        def inventory(self):
            assert not self.remote(r"find . -mindepth 1 \( ! -user shell -o -type l \) -print")
            names = sorted(s[2:] for s in self.remote("find . -type f -print").decode().splitlines()
                           if s != "./.owner")
            assert all(n in self.cfg["staged"] or re.fullmatch(r"[0-9]{1,2}/[0-3]/[01]\.v3(?:\.lock)?", n)
                       for n in names)
            return {f: h for h, f in (s.split() for s in self.remote(
                "sha256sum " + " ".join(names)).decode().splitlines())} if names else {}

        def cleanup(self):
            assert not self.remote('''for pid in $(pidof rel-join); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
            super().cleanup()

    d = Private(lab)
    assert d.serial == serial
    if cleanup:
        d.cleanup()
        return
    lock = check(root, lab)
    staged = lock["build"]["phone"]
    assert not d.owner.exists()
    out.mkdir()
    before = d.snapshot()
    p.save(out / "setup.json", dict(utc=p.now(), freeze=p.sha(out.parent / "freeze.json"), state=d.health_check()))
    secret = secrets.token_hex(24)
    directory = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before, serial=serial, dir=directory, secret=secret, staged=staged)
    p.save(d.owner, d.cfg)
    try:
        for name, src in binaries(lab).items():
            d.call("push", str(src), directory + "/" + name)
        d.remote("chmod 700 rel-join")
        assert d.inventory() == staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1] == b"6-7"
        for j, c in enumerate(lock["cases"]):
            if not c["phone"]:
                continue
            p.save(out / f"{j}-health.json", d.health_check())
            args = shlex.join(["./rel-join", p.GEN, *c["docs"], str(j), str(j % 2)])
            raw = d.remote(f"mkdir {j}\nexec taskset c0 {args}")
            record(out, j, raw, lambda name: d.remote(f"cat {j}/{name}"))
        actual = d.inventory()
        assert all(actual[n] == h for n, h in staged.items())
    finally:
        d.cleanup()


def read(out):
    meta = check(out.parent)
    receipt = p.read(out / "phone/cleanup.json")
    assert receipt["absent"] and all(receipt["before"][k] == receipt["after"][k]
                                     for k in ("identity", "names", "config", "links"))
    assert all(receipt["removed"][n] == h for n, h in meta["build"]["phone"].items())
    assert p.read(out / "phone/setup.json")["freeze"] == p.sha(out / "freeze.json")
    cases_seen, review = [], {}
    for j, case in enumerate(meta["cases"]):
        for platform in (["host", "phone"] if case["phone"] else ["host"]):
            folder = out / platform
            if platform == "phone":
                health = p.read(folder / f"{j}-health.json")
                assert health["Thermal Status"] == "0" and health["BatteryLevelLow"] == "false"
            decision = p.read(folder / f"{j}-result.json")
            replies, keys, ns = {}, {}, {}
            for k, task in enumerate(TASKS):
                name = folder / f"{j}-{k}.json"
                request = dict(question=meta["questions"][k], docs=case["docs"])
                row = binding.trace(name, request, (j+k) % 2)
                if platform == "phone":
                    assert receipt["removed"][f"{j}/{k}/0.v3"] == receipt["removed"][f"{j}/{k}/1.v3"] == \
                        sha256(bytes.fromhex(row["snapshot"])).hexdigest()
                keys[task], entry = binding.sheet_entry(request, row["answer"])
                assert review.setdefault(keys[task], entry) == entry
                replies[task] = row["answer"]
                ns[task] = row["unscanned_ns"]
            methods = procedures(case["docs"], replies)
            first, last = [TARGET.index(n) if n else -1 for n in methods["component"]]
            assert decision["ns"] >= 0 and decision == dict(first=first, last=last, swapped=last, ns=decision["ns"])
            cases_seen.append(dict(j=j, platform=platform, keys=keys, replies=replies, ns=ns, join_ns=decision["ns"],
                                   methods=methods, **case))
    assert len(cases_seen) == 70 and 224 <= len(review) <= 280
    return cases_seen, dict(sorted(review.items()))


def summarize(rows, platform):
    result = {}
    for form in FORMS:
        group = [x for x in rows if x["form"] == form and x["platform"] == platform]
        by = {tuple(x["bits"]): x for x in group}
        stats = Counter()
        for (t, a, r, s), row in by.items():
            expected = [TARGET[t ^ a], TARGET[1 ^ t ^ a]] if form != "unknown" else [UNKNOWN, UNKNOWN]
            assert expected == row["methods"]["full"]
            grades = row["grades"]
            natural = [grades[t] == "S" for t in TASKS[2:]]
            stats["natural_both"] += all(natural)
            stats["natural_correct"] += sum(natural)
            stats["natural_omitted"] += sum(grades[x] == "M" for x in TASKS[2:])
            stats["natural_wrong"] += sum(grades[x].startswith("C") for x in TASKS[2:])
            if r == s:
                def both(c):
                    return all(c["grades"][q] == "S" for q in TASKS[:2])
                x, y = both(row), both(by[t, a, 1-r, s])
                stats["pair_" + str(int(x)) + str(int(y))] += 1
            for name, pair in row["methods"].items():
                stats[name + "_both"] += pair == expected
                for orig, actual, gold in zip(natural, pair, expected):
                    stats[name + ("_correct" if actual == gold else "_wrong" if actual else "_withheld")] += 1
                    stats[name + "_lost"] += orig and actual != gold
                    stats[name + "_gained"] += not orig and actual == gold
        result[form] = dict(stats)
    subset = [r for r in rows if r["platform"] == platform]
    result["median_ns"] = dict(two=median(x["ns"]["time_K"] + x["ns"]["time_M"] for x in subset),
                               join=median(x["join_ns"] for x in subset),
                               direct=median(x["ns"][k] for x in subset for k in TASKS[2:]))
    return result


def replay(root, mode):
    out = root / "transfer"
    rows, blank = read(out)
    raw = {str(f.relative_to(out)): p.sha(f) for branch in ("host", "phone")
           for f in sorted((out / branch).glob("*.json"))}
    hashes = dict(freeze=p.sha(out / "freeze.json"), records=raw)
    if mode == "open":
        p.save(out / "observations.json", hashes)
        p.save(out / "review.json", blank)
        print(len(blank), "unique responses for review", p.sha(out / "observations.json"))
        return
    assert hashes == p.read(out / "observations.json")
    review = p.read(out / "review.json")
    assert list(review) == list(blank)
    for key, entry in review.items():
        assert dict(entry, mark=None) == blank[key] and entry["mark"] in ("S", "M", "C", "C!")
    sealed = {n: p.sha(out / n) for n in ("observations.json", "review.json")}
    if mode == "seal":
        p.save(out / "review.lock", dict(utc=p.now(), hashes=sealed))
    assert p.read(out / "review.lock")["hashes"] == sealed
    for x in rows:
        x["grades"] = {k: review[h]["mark"] for k, h in x["keys"].items()}
    results = {platform: summarize(rows, platform) for platform in ("host", "phone")}
    changes = Counter()
    for j, c in enumerate(cases()):
        if c["phone"]:
            for k in range(4):
                a, b = [p.read(out / plat / f"{j}-{k}.json")[0] for plat in ("host", "phone")]
                assert a["prompt"] == b["prompt"] and a["prompt_hex"] == b["prompt_hex"]
                for name in ("ids", "draft_hex", "snapshot"):
                    changes[name] += a[name] != b[name]
    results["differences"] = dict(changes)
    data = b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in rows)
    if mode == "seal":
        p.save(out / "summary.json", results)
        with (out / "transfer.jsonl").open("xb") as f:
            f.write(data)
    assert results == p.read(out / "summary.json") and data == (out / "transfer.jsonl").read_bytes()
    print("PASS: 224 host and 56 Motorola pairs, source, assignment and composition", sha256(data).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("freeze", "host", "phone", "cleanup", "open", "seal", "replay"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--lab", type=Path)
    ap.add_argument("--serial")
    args = ap.parse_args()
    root = args.root.resolve()
    if args.mode in ("phone", "cleanup"):
        device(root, args.lab.resolve(), args.serial, args.mode == "cleanup")
    elif args.mode in ("freeze", "host"):
        (freeze if args.mode == "freeze" else host)(root, args.lab.resolve())
    else:
        replay(root, args.mode)
