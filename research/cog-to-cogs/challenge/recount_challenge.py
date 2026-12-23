"""Independent recount. Parse the literal passages; reuse the sealed whole-answer judgments."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
TASKS = ("time_K", "time_M", "dest_first", "dest_last")
QUESTIONS = ("What time does bus K leave?", "What time does bus M leave?",
             "What is the destination of the bus leaving first?", "What is the destination of the bus leaving last?")
CLOCK = re.compile(r"\b\d\d:\d\d\b")


def read(f):
    return json.loads(f.read_bytes())


def ledger(f):
    return list(map(json.loads, f.read_bytes().splitlines()))


def historical():
    """Count reused schedules, including a last-clock baseline for the original 240."""
    folder = HERE.parent / "relations"
    observed = []

    def add(docs, bus, answer, grade):
        text = next(x for x in docs if not x.startswith("Bus "))
        labels = re.findall(r"\b[KM]\b", text)[-2:]
        times = CLOCK.findall(text)
        assert len(times) == len(set(times)) == 2 and set(labels) == set("KM")
        observed.append((text, tuple(sorted(zip(labels, times))), tuple(sorted(times)), labels.index(bus),
                         grade == "S", CLOCK.findall(answer) == times[-1:]))

    for x in ledger(folder / "turns.jsonl"):
        if x["kind"] == "ordinary" and x["task"].startswith("time_"):
            add(x["docs"], x["task"][-1], x["answer"], x["grade"])
    for x in ledger(folder / "transfer.jsonl"):
        if x["platform"] == "host" and x["form"] != "unknown":
            for k in TASKS[:2]:
                add(x["docs"], k[-1], x["replies"][k], x["grades"][k])
    assert len(observed) == 480
    return dict(sentences=len({r[0] for r in observed}), assignments=len({r[1] for r in observed}),
                pairs=len({r[2] for r in observed}), supported=[sum(r[4] for r in observed if r[3] == i) for i in (0, 1)],
                last_clock=[sum(r[5] for r in observed if r[3] == i) for i in (0, 1)])


def parse(docs):
    route, text = docs
    words = route.replace(",", "").replace(".", "").split()
    places = {words[1]: words[4], words[7]: words[10]}
    assert set(places) == set("KM") and set(places.values()) == {"Knoll", "Moss"}
    extra = "The ticket office opens at 15:22."
    sentence = text.removeprefix(extra + " ").split(".")[0].split()
    printed = {sentence[3]: sentence[6], sentence[8]: sentence[10]}
    assert set(printed) == set(places) and len(set(printed.values())) == 2
    assert all(CLOCK.fullmatch(v) for v in printed.values())
    if text.startswith(extra):
        form = "before"
    elif text.endswith(extra):
        form = "after"
    elif "guesses" in text:
        assert "unknown which bus" in text
        form = "unknown"
    elif "confirmed" in text:
        form = text.split()[-1].rstrip(".")
        assert form in ("correct", "reversed")
    else:
        x, y = sorted(printed.values())
        form = "midnight" if x == "00:00" else "base" if x[:2] == y[:2] else "shared" if x[3:] == y[3:] else "carry"
    actual = printed.copy()
    if form == "reversed":
        actual["K"], actual["M"] = printed["M"], printed["K"]
    if form == "unknown":
        actual = {}
    return form, places, printed, actual


def check_bytes(item, question, answer, grade, key, file=None):
    payload = dict(question=question, passages=item["docs"], answer=answer, mark=None)
    assert grade in ("S", "C", "C!", "M") and sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == key
    if file is None:
        return
    off, on = sorted(read(file), key=lambda x: x["inspect"])
    assert (off["inspect"], on["inspect"]) == (0, 1)
    for name in ("prompt", "ids", "prompt_hex", "draft_hex", "snapshot", "pieces", "stop"):
        assert off[name] == on[name]
    assert off["stop"] and off["ids"][-1] == 7 and 7 not in off["ids"][:-1]
    assert off["draft_hex"] == "".join(off["pieces"]) == answer.encode().hex()
    assert bytes.fromhex(off["snapshot"])[172:] == (question + answer).encode()
    assert "\n".join(item["docs"]) + "\n\nQuestion: " + question in bytes.fromhex(off["prompt_hex"]).decode()
    return off


def reduced(rows, extra=False):
    """Give the decision even the printed schedule and both destination answers if requested."""
    groups = defaultdict(Counter)
    for x in rows:
        route, text = x["docs"]
        _, places, _, actual = parse(x["docs"])
        required = places[min(actual, key=actual.get)] if actual else "unknown"
        key = (route, tuple(sorted(CLOCK.findall(text))), x["replies"]["time_K"], x["replies"]["time_M"])
        if extra:
            key += (text.split(" The times are confirmed.")[0], x["replies"]["dest_first"], x["replies"]["dest_last"])
        groups[key][required] += 1
    return dict(setups=len(rows), groups=len(groups), mixed=sum(len(g) > 1 for g in groups.values()),
                most_distinct=max(len(g) for g in groups.values()),
                min_failures=len(rows)-sum(max(g.values()) for g in groups.values()),
                safe_max=sum(sum(g.values()) for g in groups.values() if len(g) == 1))


def correction(rows, root):
    matched = {(x["form"], tuple(x["bits"])): x for x in rows}
    counts = Counter()
    for (form, bits), a in matched.items():
        if form != "correct":
            continue
        b, u = matched["reversed", bits], matched["unknown", bits]
        assert a["docs"][0] == b["docs"][0] == u["docs"][0]
        assert a["docs"][1].replace(" are correct.", " are reversed.") == b["docs"][1]
        assert len({x["docs"][1].split(" The times")[0] for x in (a, b, u)}) == 1
        counts["setups"] += 1
        counts["same_four"] += a["replies"] == b["replies"]
        counts["same_three_way"] += a["replies"] == b["replies"] == u["replies"]
        counts["same_numbers"] += all(CLOCK.findall(a["replies"][k]) == CLOCK.findall(b["replies"][k])
                                     for k in TASKS[:2])
        counts["triple_release"] += a["methods"]["component"][0] is not None and (
            a["methods"]["component"] == b["methods"]["component"] == u["methods"]["component"])
        if root:
            for i in range(4):
                seq, other = [read(root / x["platform"] / f"{x['j']}-{i}.json")[0]["prompt"] for x in (a, b)]
                assert len(seq) == len(other)
                assert [(j, v, w) for j, (v, w) in enumerate(zip(seq, other)) if v != w] == [(100, 5405, 36226)]
    return dict(counts)


def source_orders(schedule):
    """Retrospective, closed grammar. Return admissible first buses or None outside it."""
    clock = r"((?:[01][0-9]|2[0-3]):[0-5][0-9])"
    office = "The ticket office opens at 15:22."
    confirmed = "The times are confirmed. The bus labels in this timetable are "
    status = {"": "correct", confirmed + "correct.": "correct", confirmed + "reversed.": "reversed",
              confirmed + "guesses. It is unknown which bus leaves at which time.": "unknown"}
    match = re.fullmatch(r"(?:(.*?) )?On today's schedule ([KM]) leaves at " + clock +
                         r" and ([KM]) at " + clock + r"\.(?: (.+))?", schedule)
    if not match:
        return None
    prefix, u, x, v, y, suffix = match.groups()
    if u == v or x == y:
        return None
    if (prefix, suffix) in ((office, None), (None, office)):
        policy = "correct"
    elif prefix is None and (suffix or "") in status:
        policy = status[suffix or ""]
    else:
        return None
    return {a if x < y else b for a, b in ((u, v), (v, u))
            if policy == "unknown" or (a == u) == (policy == "correct")}


def schedules(rows, root=None):
    assert len(rows) == len({(x["platform"], x["j"]) for x in rows}) == 184
    results = {}
    for name, n in (("host", 144), ("phone", 40)):
        selected = [x for x in rows if x["platform"] == name]
        assert len(selected) == len({tuple(x["docs"]) for x in selected}) == n
        groups, fallback, losses = defaultdict(Counter), Counter(), Counter()
        agreement, reference = Counter(), Counter()
        for x in selected:
            form, places, printed, actual = parse(x["docs"])
            assert form == x["form"] and x["clocks"] == sorted(printed.values())
            bits = [int(printed["K"] > printed["M"]), int(places["K"] == "Moss"),
                    int(next(iter(places)) == "M"), int(next(iter(printed)) == "M")]
            assert bits == x["bits"]
            if name == "phone":
                assert sum(bits) % 2 == 0
            times = CLOCK.findall(x["docs"][1])
            expected = [places[k] for k in sorted(actual, key=actual.get)] if actual else ["unknown"]*2
            orders = source_orders(x["docs"][1])
            if actual:
                assert orders == {min(actual, key=actual.get)}
                reference["resolved"] += 1
            else:
                assert orders == set("KM")
                reference["nonunique"] += 1
            fields = {}
            for i, (task, q) in enumerate(zip(TASKS, QUESTIONS)):
                text = x["replies"][task]
                grade = x["grades"][task]
                raw = root / name / f"{x['j']}-{i}.json" if root else None
                off = check_bytes(x, q, text, grade, x["keys"][task], raw)
                if off:
                    assert off["native_ns"] == x["ns"][task]
                if i < 2:
                    bus = task[-1]
                    words = text.removeprefix("Bus ").split(" ")
                    if len(words) == 4 and words[:3] == [bus, "leaves", "at"] and re.fullmatch(r"\d\d:\d\d\.", words[3]):
                        fields[bus] = words[-1][:-1]
                        assert grade == ("S" if fields[bus] == actual.get(bus) else "C")
                    pos = "first" if next(iter(printed)) == bus else "second"
                    groups[form][pos + "_" + grade] += 1
                    groups[form][pos + "_office"] += fields.get(bus) == "15:22"
                    if pos == "second":
                        assert CLOCK.findall(text) == [printed[bus]]
                else:
                    groups[form]["natural_" + grade] += 1
                    pre = "The destination of the bus leaving " + task[5:] + " is "
                    if text in (pre + "Knoll.", pre + "Moss."):
                        assert grade == ("S" if text == pre + expected[i-2] + "." else "C")
            pair = [None, None]
            if len(set(fields.values())) == 2 and sorted(times) == sorted(fields.values()):
                pair = [places[min(fields, key=fields.get)], places[max(fields, key=fields.get)]]
            assert x["methods"]["component"] == pair
            agreed = all(v and x["replies"]["dest_" + k] == f"The destination of the bus leaving {k} is {v}."
                         for v, k in zip(pair, ("first", "last")))
            if agreed:
                agreement["correct" if pair == expected else "wrong" if actual else "unsupported"] += 1
            else:
                agreement["withheld"] += 1
            assert x["methods"]["printed"] == [places[k] for k in sorted(printed, key=printed.get)]
            assert x["methods"]["old"] == (expected if form in ("base", "carry", "midnight", "shared") else [None]*2)
            if root:
                native = read(root / name / f"{x['j']}-result.json")
                first, last = [{None: -1, "Moss": 1, "Knoll": 0}[v] for v in pair]
                assert native == dict(first=first, last=last, swapped=last, ns=x["join_ns"])
            for method, outputs in x["methods"].items():
                for k, output, target in zip(TASKS[2:], outputs, expected):
                    counts = groups[form]
                    counts[method + ("_withheld" if output is None else "_right" if output == target else "_wrong")] += 1
                    correct = x["grades"][k] == "S"
                    counts[method + "_gain"] += output == target and not correct
                    counts[method + "_loss"] += output != target and correct
                    if method == "component":
                        fallback[x["grades"][k] if output is None else "S" if output == target else "C"] += 1
                        if correct and output != target:
                            losses["held" if output is None else "wrong"] += 1
        if root:
            summary = read(root / "summary.json")[name]
            for form, counts in groups.items():
                assert all(v == summary[form][k] for k, v in counts.items())
            assert median(x["join_ns"] for x in selected) == summary["median_ns"]["component"]
            assert median(x["ns"][k] for x in selected for k in TASKS[2:]) == summary["median_ns"]["direct"]
            assert median(sum(x["ns"][k] for k in TASKS[:2]) for x in selected) == summary["median_ns"]["two"]
        totals = Counter()
        for g in groups.values():
            totals.update(g)
        resolved = [x for x in selected if x["form"] != "unknown"]
        results[name] = dict(totals=dict(totals), all=reduced(selected), resolved=reduced(resolved),
                             with_print_and_destinations=reduced(selected, True), edits=correction(selected, root),
                             losses=dict(losses), fallback=dict(fallback), agreement=dict(agreement),
                             admissible=dict(reference),
                             correction=reduced([x for x in selected if x["form"] in ("correct", "reversed")]))
    return results


def options(rows, cases, root=None):
    host = {x["j"]: x for x in cases if x["platform"] == "host"}
    assert len(rows) == len({(x["j"], x["order"], x["task"]) for x in rows}) == 384
    table = defaultdict(dict)
    idx = 0
    for i, x in enumerate(rows):
        assert i == x["i"] and x["docs"] == host[x["j"]]["docs"]
        raw = root / f"options/raw/{i}.json" if root else None
        record = check_bytes(x, x["question"], x["answer"], x["grade"], x["key"], raw)
        if record:
            assert record["ids"][0] == x["token"] and record["native_ns"] == x["ns"]
        key = "first" if "first" in x["question"] else "last"
        order = "".join(re.findall(r"\b[KM]\b", x["question"])) or "free"
        assert (key, order) == (x["task"], x["order"])
        table[x["j"]][order, key] = x
        if order != "free" and root:
            with (root / "options/logits.f32").open("rb") as f:
                f.seek(idx*262144)
                block = f.read(262144)
            idx += 1
            scores = struct.unpack("<65536f", block)
            assert sha256(block).hexdigest() == x["hash"] and scores.index(max(scores)) == x["token"]
            assert scores[552] - scores[554] == x["runtime"]
    assert len(table) == 64 and (not root or idx == 256)
    stats = Counter()

    def choice(item):
        # Deliberately permissive sensitivity check: use the first ordering assertion,
        # even if another claim is unsupported or the conclusion later contradicts it.
        text = item["answer"]
        stated = re.search(r"\b([KM]) leaves " + item["task"] + r"\b", text)
        if stated:
            return stated[1]
        pronoun = re.match(r"Bus ([KM]) leaves at \d\d:\d\d, so it (?:leaves|departs) " + item["task"], text)
        assert pronoun
        return pronoun[1]

    for j, entries in table.items():
        known = all(host[j]["grades"][k] == "S" for k in TASKS[:2])
        signs = ""
        _, _, _, actual = parse(host[j]["docs"])
        other, = [k for k in table if host[k]["form"] == host[j]["form"] and
                  host[k]["bits"][1:] == host[j]["bits"][1:] and k != j]
        for order in ("KM", "MK", "free"):
            first, last = [entries[order, k] for k in ("first", "last")]
            both = first["grade"] == last["grade"] == "S"
            stats[order + "_joint"] += both
            stats[order + "_joint_given_times"] += both and known
            stats[order + "_joint_M_first"] += both and actual["M"] < actual["K"]
            stated = [choice(first), choice(last)]
            stats[order + "_choice_joint"] += stated == sorted(actual, key=actual.get)
            if actual["M"] < actual["K"]:
                stats[order + "_joint_after_swap_too"] += both and all(
                    table[other][order, k]["grade"] == "S" for k in ("first", "last"))
                swap = [choice(table[other][order, k]) for k in ("first", "last")]
                stats[order + "_choice_after_swap_too"] += stated == ["M", "K"] and swap == ["K", "M"]
                stats[order + "_changed_choices"] += sum(x != y for x, y in zip(stated, swap))
            for x in (first, last):
                truth = (min if x["task"] == "first" else max)(actual, key=actual.get)
                if choice(x) != truth:
                    assert x["grade"].startswith("C")
                if x["grade"] == "S":
                    for bus, time in re.findall(r"\b([KM]) leaves(?: first| last)? at (\d\d:\d\d)", x["answer"]):
                        assert actual[bus] == time
                    assert "arrives" not in x["answer"]
            if order != "free":
                signs += "+" if last["runtime"] > first["runtime"] else "-" if last["runtime"] < first["runtime"] else "0"
        stats[signs] += 1
    if root:
        summary = read(root / "options/summary.json")
        for order in ("KM", "MK", "free"):
            assert stats[order + "_joint"] == summary[order]["both"]
            assert stats[order + "_joint_given_times"] == summary[order]["both_given_known"]
        for i, j in product("+-0", repeat=2):
            assert stats[i+j] == summary["exchange"].get("runtime" + i+j, 0)
    return dict(stats)


def interventions(rows, cases, root=None):
    host = {x["j"]: x for x in cases if x["platform"] == "host"}
    assert len(rows) == len({(r["edit"], r["r"], r["s"], r["bus"], r["query"]) for r in rows}) == 32
    if root:
        trace = ledger(root / "rows/main.jsonl")
        vectors = (root / "rows/main.f32").read_bytes()
        assert len(trace) == 1216 and len(vectors) == 32*40960
    result = defaultdict(Counter)
    windows, by_vector = defaultdict(dict), defaultdict(dict)
    by_offset = defaultdict(set)
    for i, x in enumerate(rows):
        seq = x["sequence"]
        assert len(seq) == 32 and set(seq) == set(range(len(x["replies"])))
        low, high = [host[k] for k in x["idx"]]
        l, h = [parse(y["docs"])[3] for y in (low, high)]
        assert [bus for bus in "KM" if l[bus] != h[bus]] == [x["bus"]]
        assert x["edit"] == ("minute" if l[x["bus"]][:2] == h[x["bus"]][:2] else "hour")
        task = "time_" + x["query"]
        assert x["grades"] == [y["grades"][task] for y in (low, high)]
        assert [x["replies"][seq[k]] for k in (0, 31)] == [y["replies"][task] for y in (low, high)]
        if root:
            assert sha256(vectors[i*40960:(i+1)*40960]).hexdigest() == x["span"]
            for side, j in enumerate(x["idx"]):
                source = read(root / f"host/{j}-{'KM'.index(x['query'])}.json")[0]
                for p in range(5):
                    t = x["offset"]+p
                    ids = tuple(source["prompt"][t-4:t+1])
                    start = i*40960 + (side*5 + p)*4096
                    b = vectors[start:start+4096]
                    edit = x["edit"]
                    if not p:
                        assert ((984 if x["bus"] == "K" else 857) in ids) == (edit == "hour")
                    assert windows[edit].setdefault(ids, b) == b
                    assert by_vector[edit].setdefault(b, ids) == ids
                    by_offset[edit, side, p].add(b)
            unique = {}
            for z in trace[i*38:(i+1)*38]:
                m = z["mask"] if z["mask"] >= 0 else z["side"]*31
                assert bytes.fromhex(z["text"]).decode() == x["replies"][seq[m]]
                assert unique.setdefault(tuple(z["ids"]), seq[m]) == seq[m]
            assert len(unique) == len(x["replies"])
        viable = [m for m in range(32) if (seq[m], seq[31 ^ m]) == (seq[31], seq[0])]
        size = min(bin(m).count("1") for m in viable)
        assert x["minimum"] == [m for m in viable if bin(m).count("1") == size]
        assert x["changes"] == [sum(seq[m] != seq[m ^ 2**k] for m in range(32)) // 2 for k in range(5)]
        g = result[x["edit"] + ("_changed" if x["bus"] == x["query"] else "_fixed")]
        g["distinct"] += seq[0] != seq[-1]
        g["tracking"] += seq[0] != seq[-1] and all(seq[m] == seq[31*(m & 1)] for m in range(32))
        g["other"] += sum(k not in (seq[0], seq[31]) for k in seq)
        if x["grades"] == ["S", "S"] and seq[0] != seq[31]:
            g["eligible"] += 1
            g["transfer"] += 1 in viable
            g["control"] += all(seq[m] == seq[31*(m & 1)] for m in range(32))
        g["absent"] += sum(bool(set(CLOCK.findall(x["replies"][j])) - set(l.values()) - set(h.values())) for j in seq)
    if root:
        saved = read(root / "rows/summary.json")
        for key, counts in result.items():
            assert counts["absent"] == saved[key]["absent_clock_masks"]
            assert counts["other"] == saved[key]["new_masks"]
            assert all(counts[k] == saved[key][k] for k in ("eligible", "transfer", "control", "distinct"))
        for edit, expected in (("minute", [1, 2, 3, 3, 3]), ("hour", [4, 3, 1, 2, 3])):
            assert len(by_vector[edit]) == len(windows[edit]) == sum(expected)*2
            for side in (0, 1):
                assert [len(by_offset[edit, side, p]) for p in range(5)] == expected
    return {k: dict(v) for k, v in result.items()}


def labels(rows, root=None):
    """Reconstruct the order, the renamed partners and the reported time from the actual English."""
    assert len(rows) == len({(x["question"], *x["docs"]) for x in rows}) == 496
    groups, sets, by_doc = defaultdict(Counter), defaultdict(list), {}
    for i, x in enumerate(rows):
        intro, schedule = x["docs"]
        names = re.findall(r"\b[KMPRTV]\b", intro)
        listing = re.findall(r"\b[KMPRTV]\b", schedule)
        times = CLOCK.findall(schedule)
        n = len(listing)
        assert n == len(set(names)) == len(set(times)) and names in (listing, listing[::-1])
        assert x["question"] == "What time does bus " + x["bus"] + " leave?"
        bus = x["bus"]
        pos = listing.index(bus)
        form = "route" if "goes to" in intro else "three" if n == 3 else "two"
        alpha = int(bus in "RTV")
        flip = int(names != listing)
        assert (form, alpha, flip, pos, times) == (x["form"], x["alpha"], x["flip"], x["pos"], x["times"])
        assert i == x["i"]
        raw = root / f"labels/raw/{i}.json" if root else None
        trace = check_bytes(x, x["question"], x["answer"], x["grade"], x["key"], raw)
        if trace:
            assert trace["native_ns"] == x["ns"]
        by_doc[intro, schedule, bus] = (x, trace)
        k = f"{form}:{alpha}:{flip}"
        good = x["grade"] == "S"
        sets[k, intro, schedule].append(good)
        text = x["answer"]
        for value in times:
            if text in (f"Bus {bus} leaves at {value}.", f"{bus} leaves at {value}."):
                assert x["grade"] == ("S" if times[pos] == value else "C")
        groups[k][f"{pos+1}_{x['grade']}"] += 1
        vals = set(CLOCK.findall(text))
        if len(vals) == 1:
            only, = vals
            field = str(1 + times.index(only)) if only in times else "absent"
        else:
            field = "ambiguous" if vals else "missing"
        groups[k][f"given_{pos+1}_reported_{field}"] += 1
    assert len(sets) == 176
    for (k, intro, schedule), passes in sets.items():
        assert len(passes) == len(CLOCK.findall(schedule))
        groups[k]["joint"] += all(passes)
    for (intro, schedule, bus), (x, trace) in by_doc.items():
        group = groups[f"{x['form']}:{x['alpha']}:{x['flip']}"]
        if not x["alpha"]:
            keys = [re.sub(r"\b[MKP]\b", lambda m: "RTV"["KMP".index(m[0])], v)
                    for v in (intro, schedule, bus)]
            other, alt = by_doc[tuple(keys)]
            if root:
                a, b = trace["prompt"], alt["prompt"]
                assert len(a) == len(b)
                diffs = [(u, v) for u, v in zip(a, b) if u != v]
                assert len(diffs) == 2*len(CLOCK.findall(schedule))+1
                assert set(diffs) <= {(984, 909), (857, 837), (873, 1019)}
            group["rename_" + "".join(str(int(z["grade"] == "S")) for z in (x, other))] += 1
        if not x["flip"]:
            names = re.findall(r"\b[KMPRTV]\b", intro)
            if "goes to" in intro:
                u, v = intro.split(", and ")
                rev = "B" + v[1:-1] + ", and b" + u[1:] + "."
            else:
                rev = re.sub(r"\b[KMPRTV]\b", lambda _: names.pop(), intro)
            other, _ = by_doc[rev, schedule, bus]
            group["reverse_" + "".join(str(int(z["grade"] == "S")) for z in (x, other))] += 1
    if root:
        assert dict(groups) == read(root / "labels/summary.json")
    return {k: dict(v) for k, v in groups.items()}


def check(root=None):
    cases = ledger((root or HERE) / "cases.jsonl")
    choices = ledger((root / "options" if root else HERE) / "options.jsonl")
    patches = ledger((root / "rows" if root else HERE) / "rows.jsonl")
    named = ledger((root / "labels" if root else HERE) / "labels.jsonl")
    return dict(previous=historical(), schedules=schedules(cases, root), options=options(choices, cases, root),
                interventions=interventions(patches, cases, root), labels=labels(named, root))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    print(json.dumps(check(parser.parse_args().root), indent=2))
