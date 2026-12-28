"""Fixed regression panel for the revised runtime, separate from the original P1 grade."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from random import Random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1
from p1 import d, e, ev, p0, r, reviews, verified, withdrawal

HERE = d.HERE
FOLDER = HERE/"validation"
FILES = ("requests.jsonl", "repeat.jsonl")
SOURCES = ("validation.py", "VALIDATION.md", "withdrawal.py", "verified.py", "reviews.py",
           "reviews.jsonl", "p1.py", "freeze.jsonl", "records/records.sha256", "results.jsonl",
           "checked.py", "checked.jsonl", "shapes.py", "shapes.jsonl")
REPEAT = (0, 5, 10, 15)


def available():
    _, old_buses, old_times = d.history()
    buses, times = set(old_buses), set(old_times)
    previous, controls = d.cases()
    for bus, body in [(x["route"], x["body"]) for x in previous] + [(b,s) for b,s,_ in controls]:
        buses.add(bus)
        buses.update(re.findall(r"\b[0-9]{3,4}\b", body))
        times.update(e.CLOCK.findall(body))
    for bus, old, new in reviews.CHANGES:
        assert bus not in buses and old != new and old not in times and new not in times
        buses.add(bus)
        times.update((old, new))
    return buses, times


def cases():
    buses, times = available()
    rng = Random(407137)
    pool = [[str(i) for i in span if str(i) not in buses]
            for span in (range(100, 1000), range(1000, 10000))]
    for ids in pool:
        rng.shuffle(ids)
    clocks = [f"{m//60:02}:{m%60:02}" for m in range(1440)]
    rows, controls = [], []
    for block in range(16):
        layout, level = block%4, block//4
        bus, other, third, missing = (pool[level%2].pop() for _ in range(4))
        step = 1 if level < 2 else 60
        pairs = [(x,y) for x,y in zip(clocks, clocks[step:]) if x not in times and y not in times
                 and (step == 60 or x[:2] == y[:2])]
        a,b = rng.choice(pairs)
        times.update((a,b))
        x = rng.choice([t for t in clocks if t not in times])
        times.add(x)
        lines = [f"Bus {other} leaves at {a}.", f"Bus {third} leaves at {x}."]
        for panel, families in zip(d.PANELS, (p0.d.SEEN, p0.d.NEW, d.ADDITIONAL)):
            for family, twins in enumerate(families):
                for role, form in enumerate(twins):
                    for left, right in ((a,b), (b,a)):
                        text = f"Bus {bus} {form.format(left,right)}."
                        parts = lines[:] if layout else []
                        parts.insert(max(0,layout-1), text)
                        rows.append(dict(block=block, panel=panel, family=family, role=role,
                                         route=bus, body=" ".join(parts), gold=(left,right)[role]))
        update = f"Bus {bus} had {a} replaced by {b}."
        rule = f"Bus {bus} departs at {a} and no longer leaves at {b}."
        literal = f"Bus {bus} leaves at {a}."
        controls.extend((
            (bus, literal, a), (missing, literal, "UNKNOWN"),
            (bus, literal + f" Bus {bus} leaves at {b}.", "CONFLICT"),
            (bus, rule+" "+update, "ABSTAIN"), (bus, update+" "+literal, "ABSTAIN"),
            (bus, update+" Pending approval.", "ABSTAIN"),
            (bus, rule+" Service cancelled.", "ABSTAIN"),
            (bus, rule.replace("departs", "might depart"), "ABSTAIN"),
            (bus, update.replace("had", "may have"), "ABSTAIN"),
            (bus, f"Bus {bus} will depart at the later of {a} or {b}.", "ABSTAIN"),
            (bus, f"Bus {bus} has replaced {a} with {b} on Fridays only.", "ABSTAIN"),
            (bus, f"Bus {bus} now runs at {a} rather than {b}.", "ABSTAIN"),
        ))
    assert len(rows) == len({(x["route"],x["body"]) for x in rows}) == 768
    assert len(controls) == 192
    return rows, controls


def manifest():
    rows, controls = cases()
    inputs = [d.parse(row) for row in rows]
    assert {r.form(x) for x in inputs} == r.FORMS
    return dict(parent=d.locked(), sources={s:p0.d.sha(HERE/s) for s in SOURCES},
                lessons=e.digest(p1.seed().snapshot()), probes=e.digest(p1.calibration()),
                rows=e.digest(rows), controls=e.digest(controls),
                prompts=e.digest([(x.prompts(), x.options(), r.exchanged(x).prompts()[1])
                                  for x in inputs]),
                repeat=e.digest([i for i,x in enumerate(rows) if x["block"] in REPEAT]))


def locked():
    path = HERE/"validation.jsonl"
    if e.compact(manifest())+"\n" != path.read_text():
        raise ValueError("validation manifest changed")
    return p0.d.sha(path)


def collect(checkpoint, dest, repeat):
    from measure import Reader, encode, t
    lock = locked()
    rows, _ = cases()
    if dest.exists():
        raise FileExistsError(dest)
    data = []
    with Reader(checkpoint) as reader, t.inference_mode():
        for i,row in enumerate(rows):
            if repeat and row["block"] not in REPEAT:
                continue
            case = d.parse(row)
            if repeat:
                raw = reader.audit(case)
                # Audit the signature at its actual input shape: one bare chat prefix.
                chat = ("<|startoftext|><|im_start|>user\n"+case.prompts()[1]+
                        "<|im_end|>\n<|im_start|>assistant\n")
                u,v = [len(encode(reader.tok, chat[:m.start()].rstrip()))-1
                       for m in e.CLOCK.finditer(chat)]
                x = t.tensor([encode(reader.tok, chat)], device=reader.meta["device"])
                h = reader.model.model(input_ids=x, use_cache=False).last_hidden_state.cpu()[0]
                raw["suffix_state"] = raw["state"]
                raw["state"] = f"{e.ternary((h[v].float()-h[u].float()).tolist()):0512x}"
            else:
                raw = reader(case)
            e.observe(case, raw)
            data.append(dict(index=i, original=raw,
                             swapped=reader.focused(r.exchanged(case), audit=repeat)))
    header = dict(freeze=lock, base=e.BASE, repeat=repeat, device=reader.meta["device"],
                  revision=reader.meta["revision"], python=reader.meta["python"])
    with dest.open("x") as out:
        for item in (header, *data):
            print(e.compact(item), file=out)
    print(dest.name, len(data), "requests; parameter hashes verified")


def ledger(folder):
    return "".join(f"{p0.d.sha(folder/name)}  {name}\n" for name in FILES)


def load(folder=FOLDER):
    lock = locked()
    if ledger(folder) != (folder/"records.sha256").read_text():
        raise ValueError("changed validation records")
    rows, guards = cases()
    tables = []
    for j,name in enumerate(FILES):
        header,*data = map(json.loads, (folder/name).read_bytes().splitlines())
        assert header["freeze"] == lock and header["base"] == e.BASE
        assert header["repeat"] is bool(j) and header["device"] == "mps"
        assert [x["index"] for x in data] == [i for i,row in enumerate(rows)
                                             if not j or row["block"] in REPEAT]
        tables.append({x["index"]:x for x in data})
    return rows, guards, *tables


def predictions(case, record, votes, old, updated):
    comparison, _ = ev.run(case, record, votes, old)
    def original(request):
        assert request == case
        return record["original"]
    def score(request):
        assert request == r.exchanged(case)
        return record["swapped"]
    args = (case.route, case.body, original, score, votes)
    guard = withdrawal.direct(old, case.route, case.body)
    final = verified.decide(updated, *args)
    choices = dict(baseline=comparison["baseline"], focus=comparison["focused"],
                   p1=comparison["recovered"],
                   checked=withdrawal.decide(old, *args).decision.time,
                   verified128=verified.decide(old, *args).decision.time,
                   substitution=guard.time if guard else comparison["probes"],
                   verified140=final.decision.time)
    return choices, final


def summarize(rows, guards, records, repeat):
    old, updated, votes = d.history()[0], p1.seed(), p1.calibration()
    def forbidden(*_):
        raise AssertionError("guard called the model")
    controls, reasons, delta = Counter(), Counter(), Counter()
    for bus,text,expected in guards:
        reply = verified.decide(updated, bus, text, forbidden, forbidden, {}).decision
        assert (reply.time or reply.status) == expected
        controls[reply.status] += 1
    results, answers, by_panel, order, checks = {}, [], {}, {}, Counter()
    differences = []
    for i,row in enumerate(rows):
        case = d.parse(row)
        choices, out = predictions(case, records[i], votes, old, updated)
        marks = {k:ev.status(v, row["gold"]) for k,v in choices.items()}
        for name,mark in marks.items():
            results.setdefault(name, Counter())[mark] += 1
            by_panel.setdefault(row["panel"], {}).setdefault(name, Counter())[mark] += 1
            if row.get("variant") != "stable":
                pair = (row["panel"],row["block"],row["family"],row["role"])
                order.setdefault(pair, {}).setdefault(name, []).append(mark == "right")
        delta[marks["verified128"]+" -> "+marks["verified140"]] += 1
        reasons[out.decision.reason] += 1
        answers.append((i, choices, e.asdict(out.decision)))
        if i in repeat:
            left, right = records[i], repeat[i]
            a, b = left["original"], right["original"]
            checks["changed_masks"] += a["state"] != b["state"]
            checks["suffix_differences"] += a["state"] != b["suffix_state"]
            checks["changed_preferences"] += e.observe(case,a).actions() != e.observe(case,b).actions()
            checks["changed_decisions"] += predictions(case,right,votes,old,updated) != (choices,out)
            for x,y in zip(a["scores"]+[left["swapped"]["scores"]], b["scores"]+[right["swapped"]["scores"]]):
                assert set(x) == set(y)
                for clock in x:
                    differences.extend(abs(u-v) for u,v in zip(x[clock], y[clock]))
    assert all(len(v) == 2 for pair in order.values() for v in pair.values())
    for name,counts in results.items():
        counts["pairs"] = sum(all(pair[name]) for pair in order.values())
    if repeat:
        assert len(repeat) == 192 and len(differences) == 5184
        checks.update(tokens=len(differences), deviations=sum(x>1e-4 for x in differences))
        checks["max_delta"] = max(differences)
    return dict(totals=results, panels=by_panel, controls=controls, reasons=reasons,
                changes=delta, audit=checks, traces=e.digest(answers))


def report(folder=FOLDER):
    results = summarize(*load(folder))
    main, checks = results["totals"]["verified140"], results["audit"]
    results["passed"] = (not main["wrong"] and main["right"] >= .95*768 and main["pairs"] >= .95*384
                         and all(x["verified140"]["right"] >= .95*256 for x in results["panels"].values())
                         and not any(checks[k] for k in ("changed_masks", "changed_preferences",
                                                        "changed_decisions", "deviations")))
    return results


def retrospective():
    rows, guards, records, _, _, _ = ev.load()
    return summarize(rows, guards, records, {})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("manifest", "requests", "repeat", "report", "retrospective"))
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.mode in ("requests", "repeat"):
        if not args.checkpoint or args.folder.resolve() == FOLDER.resolve():
            parser.error("supply --checkpoint and a separate --folder")
        collect(args.checkpoint, args.folder/(args.mode+".jsonl"), args.mode == "repeat")
    elif args.mode == "manifest":
        print(e.compact(manifest()))
    elif args.mode == "retrospective":
        print(e.compact(retrospective()))
    else:
        print(e.compact(report(args.folder)))
