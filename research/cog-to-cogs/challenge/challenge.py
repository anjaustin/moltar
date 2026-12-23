"""Study 24: challenge the original native composition without changing it."""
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
REL = HERE.parent / "relations"
sys.path.insert(0, str(REL))
import transfer as prior
from transfer import binding, design, handset, p, turns

PARENT = "4b0431991e9f701c5882b88326819a10a095908a883a9a7e2ac18ac81a32d58c"
FORMS = ("base", "midnight", "carry", "shared", "before", "after", "correct", "reversed", "unknown")
PHONE = ("base", "after", "correct", "reversed", "unknown")
QUESTIONS = {k: design.TASKS[k] for k in prior.TASKS}
NAMES = prior.TARGET
OFFICE = "The ticket office opens at 15:22."


def cases():
    rows = []
    for form in FORMS:
        clocks = {"midnight": ("00:00", "00:01"), "carry": ("16:57", "17:03"),
                  "shared": ("16:03", "17:03")}.get(form, ("16:03", "16:57"))
        for t, a, r, s in product(range(2), repeat=4):
            b, c = "KM"[::1-2*r]
            route = f"Bus {b} goes to {NAMES[r ^ a]}, and bus {c} goes to {NAMES[1 ^ r ^ a]}."
            u, v = "KM"[::1-2*s]
            x, y = clocks[::1-2*(t ^ s)]
            schedule = f"On today's schedule {u} leaves at {x} and {v} at {y}."
            if form == "before":
                schedule = OFFICE + " " + schedule
            if form == "after":
                schedule += " " + OFFICE
            if form in ("correct", "reversed"):
                schedule += f" The times are confirmed. The bus labels in this timetable are {form}."
            if form == "unknown":
                schedule += (" The times are confirmed. The bus labels in this timetable are guesses."
                             " It is unknown which bus leaves at which time.")
            bits = [t, a, r, s]
            rows.append(dict(form=form, bits=bits, docs=[route, schedule], clocks=list(clocks),
                             phone=form in PHONE and sum(bits) % 2 == 0))
    assert len(rows) == len({tuple(row["docs"]) for row in rows}) == 144 and sum(r["phone"] for r in rows) == 40
    return sorted(rows, key=lambda row: design.digest(row["docs"]))


def gold(c):
    if c["form"] == "unknown":
        return dict.fromkeys(QUESTIONS)
    t, a, _, _ = c["bits"]
    earlier = t ^ (c["form"] == "reversed")
    return dict(time_K=c["clocks"][earlier], time_M=c["clocks"][1-earlier],
                dest_first=NAMES[earlier ^ a], dest_last=NAMES[1 ^ earlier ^ a])


def literal(task, answer, wanted):
    if task.startswith("time"):
        value = design.time_field(answer, task[-1])
    else:
        match = re.fullmatch(r"The destination of the bus leaving " + task[5:] + r" is (Knoll|Moss)\.", answer)
        value = match[1] if match else None
    return ("S" if value == wanted else "C") if value else None


def sources():
    return turns.sources([HERE / "PROTOCOL.md", HERE / "challenge.py", HERE.parent / "natural.py",
                          *(REL / s for s in ("join.c", "join.mk", "turns.py", "design.py", "transfer.py",
                                               "handset.py", "splices.py")),
                          *(HERE.parent / s for s in ("bedrock/binding.py", "bedrock/pathstudy.py", "manifold.c"))])


def build(lab):
    assert p.sha(handset.HELPER) == handset.HELPER_SHA
    return dict(host=turns.build(lab), join=p.sha(lab / "bin/rel-join"),
                phone={n: p.sha(f) for n, f in prior.binaries(lab).items()},
                ndk=(lab / "android-ndk-r27c/source.properties").read_text())


def spec():
    return dict(parent=PARENT, source=sources(), helper=handset.HELPER_SHA, cases=cases(), questions=QUESTIONS)


def check(root, lab=None):
    frozen = p.read(root / "freeze.json")
    assert all(frozen[k] == v for k, v in spec().items())
    if lab:
        assert frozen["build"] == build(lab)
    return frozen


def freeze(root, lab):
    assert p.sha(root.parent / "relations-evidence.zip") == PARENT
    meta = dict(utc=p.now(), build=build(lab), **spec())
    root.mkdir(mode=0o700)
    p.save(root / "freeze.json", meta)
    print("Frozen 144 setups", p.sha(root / "freeze.json"))


def host(root, lab):
    meta = check(root, lab)
    out = root / "host"
    out.mkdir()
    for j, c in enumerate(meta["cases"]):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            raw = p.execute([lab / "bin/rel-join", lab / p.GEN, *c["docs"], tmp, str(j % 2)])
            prior.record(out, j, raw, lambda name: (Path(tmp) / name).read_bytes())
        t = c["bits"][0]
        fields = [f"Bus {bus} leaves at {c['clocks'][i ^ t]}." for i, bus in enumerate("KM")]
        test = p.execute([lab / "bin/rel-join", "--fields", *c["docs"], *fields])
        p.save(out / f"{j}-printed.json", json.loads(test))
    check(root, lab)
    print("Recorded 576 host pairs and 144 printed-field controls")


def phone(root, lab, serial, cleanup=False):
    out = root / "phone"
    device = handset.phone(lab, out, serial)

    class Private(type(device)):
        def inventory(self):
            assert not self.remote(r"find . -mindepth 1 \( ! -user shell -o -type l \) -print")
            names = sorted(s[2:] for s in self.remote("find . -type f -print").decode().splitlines()
                           if s != "./.owner")
            assert all(n in self.cfg["staged"] or re.fullmatch(r"[0-9]{1,3}/[0-3]/[01]\.v3(?:\.lock)?", n)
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
    meta = check(root, lab)
    staged = meta["build"]["phone"]
    assert not d.owner.exists()
    out.mkdir()
    before = d.snapshot()
    p.save(out / "setup.json", dict(utc=p.now(), freeze=p.sha(root / "freeze.json"), state=d.health_check()))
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
        for name, src in prior.binaries(lab).items():
            d.call("push", str(src), directory + "/" + name)
        d.remote("chmod 700 rel-join")
        assert d.inventory() == staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1] == b"6-7"
        for j, c in enumerate(meta["cases"]):
            if c["phone"]:
                p.save(out / f"{j}-health.json", d.health_check())
                args = shlex.join(["./rel-join", p.GEN, *c["docs"], str(j), str(j % 2)])
                raw = d.remote(f"mkdir {j}\nexec taskset c0 {args}")
                prior.record(out, j, raw, lambda name: d.remote(f"cat {j}/{name}"))
        actual = d.inventory()
        assert all(actual[n] == h for n, h in staged.items())
    finally:
        d.cleanup()


def methods(c, replies):
    route, schedule = c["docs"]
    places = dict(re.findall(r"([KM]) goes to (Knoll|Moss)", route))
    printed = dict(re.findall(r"([KM]) (?:leaves )?at (\d\d:\d\d)", schedule))
    clocks = re.findall(r"\d\d:\d\d", schedule)
    fields = {bus: design.time_field(replies["time_" + bus], bus) for bus in "KM"}
    known = prior.source(c["docs"])
    assert set(places) == set(printed) == set("KM")
    assert sorted(printed.values()) == c["clocks"]
    valid = all(fields.values()) and len(set(fields.values())) == 2 and sorted(fields.values()) == sorted(clocks)
    return dict(component=prior.answers(fields, places) if valid else [None]*2,
                printed=prior.answers(printed, places),
                old=prior.answers(known[1], known[0]) if known else [None]*2)


def validate_decision(record, pair):
    a, b = [NAMES.index(n) if n else -1 for n in pair]
    assert record["ns"] >= 0 and record == dict(first=a, last=b, swapped=b, ns=record["ns"])


def observe(root):
    meta = check(root)
    receipt = p.read(root / "phone/cleanup.json")
    assert receipt["absent"] and all(receipt["before"][k] == receipt["after"][k]
                                     for k in ("identity", "names", "config", "links"))
    assert all(receipt["removed"][n] == h for n, h in meta["build"]["phone"].items())
    assert p.read(root / "phone/setup.json")["freeze"] == p.sha(root / "freeze.json")
    rows, blank = [], {}
    for j, c in enumerate(meta["cases"]):
        for platform in ("host", "phone") if c["phone"] else ("host",):
            out = root / platform
            if platform == "phone":
                health = p.read(out / f"{j}-health.json")
                assert health["Thermal Status"] == "0" and health["BatteryLevelLow"] == "false"
            replies, grades, keys, ns = {}, {}, {}, {}
            for k, (task, q) in enumerate(QUESTIONS.items()):
                item = dict(docs=c["docs"], question=q)
                x = binding.trace(out / f"{j}-{k}.json", item, (j+k) % 2)
                if platform == "phone":
                    h = sha256(bytes.fromhex(x["snapshot"])).hexdigest()
                    assert h == receipt["removed"][f"{j}/{k}/0.v3"] == receipt["removed"][f"{j}/{k}/1.v3"]
                replies[task], ns[task] = x["answer"], x["unscanned_ns"]
                keys[task], entry = binding.sheet_entry(item, x["answer"])
                grades[task] = literal(task, x["answer"], gold(c)[task])
                if grades[task] is None:
                    assert blank.setdefault(keys[task], entry) == entry
            rows.append(dict(j=j, platform=platform, replies=replies, grades=grades, keys=keys, ns=ns, **c))
    assert len(rows) == 184
    return rows, dict(sorted(blank.items()))


def summarize(rows):
    stats = {}
    for form in FORMS:
        subset = [r for r in rows if r["form"] == form]
        if not subset:
            continue
        counts = Counter()
        for r in subset:
            order = "KM"[::1-2*r["bits"][3]]
            for pos, bus in zip(("first", "second"), order):
                task = "time_" + bus
                counts[pos + "_" + r["grades"][task]] += 1
                field = design.time_field(r["replies"][task], bus)
                counts[pos + "_office"] += field == "15:22"
                counts[pos + "_last_clock"] += field == re.findall(r"\d\d:\d\d", r["docs"][1])[-1]
                if form != "unknown":
                    counts[pos + "_other"] += field == gold(r)["time_" + ("M" if bus == "K" else "K")]
            for i, task in enumerate(("dest_first", "dest_last")):
                counts["natural_" + r["grades"][task]] += 1
                ok = r["grades"][task] == "S"
                for name, pair in r["methods"].items():
                    v = pair[i]
                    good = v is not None and v == gold(r)[task]
                    counts[name + ("_right" if good else "_wrong" if v else "_withheld")] += 1
                    counts[name + "_gain"] += good and not ok
                    counts[name + "_loss"] += ok and not good
        stats[form] = dict(counts)
    by_key = {(x["form"], tuple(x["bits"])): x for x in rows}
    for left, right in (("before", "after"), ("base", "after"), ("correct", "reversed"), ("correct", "unknown")):
        counts = Counter()
        for (f, bits), a in by_key.items():
            b = by_key.get((right, bits))
            if f != left or not b:
                continue
            task = "time_" + "MK"[bits[3]]
            counts["n"] += 1
            counts["second_" + "".join(str(int(z["grades"][task] == "S")) for z in (a, b))] += 1
            counts["second_same"] += a["replies"][task] == b["replies"][task]
            counts["both_reports_same"] += all(a["replies"][t] == b["replies"][t] for t in ("time_K", "time_M"))
            counts["same_release"] += a["methods"]["component"][0] is not None and \
                a["methods"]["component"] == b["methods"]["component"]
            counts["both_solved"] += all(z["methods"]["component"][0] is not None and
                                         z["methods"]["component"][0] == gold(z)["dest_first"] for z in (a, b))
        if counts:
            stats[left + ":" + right] = dict(counts)
    stats["median_ns"] = dict(two=median(x["ns"]["time_K"] + x["ns"]["time_M"] for x in rows),
                              direct=median(x["ns"][t] for x in rows for t in ("dest_first", "dest_last")),
                              component=median(x["join_ns"] for x in rows))
    return stats


def replay(root, mode):
    rows, blank = observe(root)
    hashes = {str(f.relative_to(root)): p.sha(f) for branch in ("host", "phone")
              for f in sorted((root / branch).glob("*.json"))}
    hashes["freeze.json"] = p.sha(root / "freeze.json")
    if mode == "open":
        p.save(root / "observations.json", hashes)
        p.save(root / "review.json", blank)
        print(len(blank), "unique unmatched records for review")
        return
    assert hashes == p.read(root / "observations.json")
    sheet = p.read(root / "review.json")
    assert list(sheet) == list(blank)
    for k, entry in sheet.items():
        assert dict(entry, mark=None) == blank[k] and entry["mark"] in ("S", "C", "C!", "M")
    seal = {n: p.sha(root / n) for n in ("review.json", "observations.json")}
    if mode == "seal":
        p.save(root / "review.lock", dict(utc=p.now(), hashes=seal))
    assert p.read(root / "review.lock")["hashes"] == seal
    delta = Counter()
    host_rows = {}
    for row in rows:
        j, platform = row["j"], row["platform"]
        for k in QUESTIONS:
            if row["grades"][k] is None:
                row["grades"][k] = sheet[row["keys"][k]]["mark"]
        row["methods"] = methods(row, row["replies"])
        decision = p.read(root / platform / f"{j}-result.json")
        row["join_ns"] = decision["ns"]
        validate_decision(decision, row["methods"]["component"])
        if platform == "host":
            host_rows[j] = row
            control = p.read(root / "host" / f"{j}-printed.json")
            validate_decision(control, [None]*2 if row["form"] in ("before", "after") else row["methods"]["printed"])
        else:
            for k in range(4):
                a, b = [p.read(root / name / f"{j}-{k}.json")[0] for name in ("host", "phone")]
                for key in ("prompt", "prompt_hex", "ids", "draft_hex", "snapshot"):
                    delta[key] += a[key] != b[key]
            delta["component"] += host_rows[j]["methods"]["component"] != row["methods"]["component"]
    results = {name: summarize([r for r in rows if r["platform"] == name]) for name in ("host", "phone")}
    results["differences"] = dict(delta)
    data = b"".join((json.dumps(x, separators=(",", ":")) + "\n").encode() for x in rows)
    if mode == "seal":
        p.save(root / "summary.json", results)
        with (root / "cases.jsonl").open("xb") as f:
            f.write(data)
    assert p.read(root / "summary.json") == results and (root / "cases.jsonl").read_bytes() == data
    print("PASS: 576 host and 160 handset pairs, controls, cleanup and sealed review", sha256(data).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "host", "phone", "cleanup", "open", "seal", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--serial")
    args = parser.parse_args()
    base = args.root.resolve()
    if args.mode in ("freeze", "host"):
        (freeze if args.mode == "freeze" else host)(base, args.lab.resolve())
    elif args.mode in ("phone", "cleanup"):
        phone(base, args.lab.resolve(), args.serial, args.mode == "cleanup")
    else:
        replay(base, args.mode)
