"""Independent reader of studies 11–14. No imports from the collectors."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
import math
from pathlib import Path
import re
from statistics import median
import struct


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open("rb") as src:
        for data in iter(lambda: src.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def exact(root, table):
    for name, expected in table.items():
        assert digest(root / name) == expected, name


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def score(terms):
    """Use the four signed integer products, without unpacking the checkpoint."""
    assert len(terms) == 4
    total = 0
    for integer, weight, activation in terms:
        assert type(integer) is int and abs(integer) <= 32 * 128 * 127 * 256
        assert struct.unpack("<e", struct.pack("<e", weight))[0] == weight
        assert f32(activation) == activation
        total = f32(total + f32(f32(integer) * f32(weight * activation)))
    return total


def check_scalar(row, logits, pair):
    assert row["separate_diff"] == 0
    assert 0 <= row["fused_diff"] <= 65536
    a, b = pair
    assert row["a"] == logits[a] and row["b"] == logits[b]
    assert row["best"] == logits.index(max(logits))
    terms = {i: parts for i, *parts in row["terms"]}
    assert sorted(terms) == sorted(pair)
    assert [p[2] for p in terms[a]] == [p[2] for p in terms[b]]
    for i in pair:
        assert score(terms[i]) == logits[i]
    assert max(abs(row[name] - row["dense_" + name]) for name in "ab") <= row["max_error"]


def aggregate(rows):
    return dict(scores=65536 * len(rows),
                fused_diff=sum(r["fused_diff"] for r in rows),
                separate_diff=sum(r["separate_diff"] for r in rows),
                winner_changes=sum(r["best"] != r["dense_best"] for r in rows),
                reversals=sum((r["a"] > r["b"]) != (r["dense_a"] > r["dense_b"]) for r in rows),
                max_error=max(r["max_error"] for r in rows))


def vocab(f):
    raw = f.read(262144)
    values = struct.unpack("<65536f", raw)
    assert all(map(math.isfinite, values))
    return raw, values


def candidates(tour):
    return (31077, 3979) if tour else (8459, 41749)


def marginal(margins, winners):
    # Traverse the actual orders, avoiding the combinatorial shortcut.
    sums = [0] * 6
    changed = [set() for _ in sums]
    for order in permutations(range(6)):
        state = 0
        for i in order:
            other = state + 2 ** i
            sums[i] += margins[other] - margins[state]
            if winners[other] != winners[state]:
                changed[i].add(state)
            state = other
    return [(s / 720, len(c)) for s, c in zip(sums, changed)]


def paths(root):
    ref = root / "ref"
    stamp = load(root / "freeze.json")
    exact(root, load(root / "observations.json"))
    exact(root, stamp["ref"])
    exact(Path(__file__).parent, stamp["source"])
    assert digest(root / "pairs.txt") == stamp["payload"]
    assert digest(ref / "layers.f32") == digest(root / "repeat-layers.f32") == \
        "df76709280fb776e6e30035d69ac963c66121b951e735cc3e0b691df299f86ed"
    assert digest(ref / "logits.f32") == digest(root / "repeat-logits.f32") == \
        "5924ba3b08ae6387a8f9b465b440ab9d6dae479843688c0af1c020c760f2df7e"
    result = load(root / "results.json")
    scalars = load(root / "projection.json")
    assert len(scalars) == 40 and aggregate(scalars) == result["archived"]
    with (ref / "logits.f32").open("rb") as f:
        for i, row in enumerate(scalars):
            check_scalar(row, vocab(f)[1], candidates(i < 20))
    positions = load(root / "positions.json")
    lines = (root / "pairs.txt").read_text().splitlines()
    assert len(positions) == len(lines) == len(stamp["pairs"]) == len(result["pairs"]) == 6
    endpoints = {}
    with (root / "scores.f32").open("rb") as f, (root / "final.f32").open("rb") as g:
        for (name, left, right, k), line, pos in zip(stamp["pairs"], lines, positions):
            a, b = candidates(left == "4")
            x, y = [load(ref / (j + ".json"))[0] for j in (left, right)]
            px, py = x["prompt"], y["prompt"]
            prefix = x["ids"][:k]
            assert list(map(int, line.split())) == [len(px), k] + px + prefix + py + prefix
            n = len(px) + k
            assert pos["n"] == n and pos["masks"] == 64
            assert (px + prefix)[-21:] == (py + prefix)[-21:]
            diff = {i for i in range(len(px)) if px[i] != py[i]}
            data = result["pairs"][name]
            assert sorted(diff) == data["edits"]
            # An upper bound on reach, without assuming a byte change survives.
            layers = [2, 5, 8, 10, 12, 14]
            assert len(pos["changed_inputs"]) == 16 and len(pos["boundary"]) == 6
            for layer, actual in enumerate(pos["changed_inputs"]):
                assert actual == sorted(set(actual)) and set(actual) <= diff
                if layer == 0:
                    assert set(actual) == diff
                if layer in layers:
                    border = pos["boundary"][layers.index(layer)]
                    limit = n - 1 - 2 * len(set(range(layer + 1, 16)) - set(layers))
                    assert (border["layer"], border["limit"]) == (layer, limit)
                    for kind in ("keys", "values"):
                        assert border[kind] == sorted(set(border[kind]))
                        assert set(border[kind]) <= (set(actual) & set(range(limit)))
                    diff = set(range(min(diff), n))
                else:
                    diff = {j + d for j in diff for d in range(3) if j + d < n}
            margins, winners = [], []
            for mask in range(64):
                raw, v = vocab(f)
                final = g.read(4096)
                assert all(map(math.isfinite, struct.unpack("<1024f", final)))
                winners.append(v.index(max(v)))
                margins.append(v[a] - v[b])
                if mask in (0, 63):
                    key = tuple((py if mask else px) + prefix)
                    assert endpoints.setdefault(key, (raw, final)) == (raw, final)
            assert winners == data["ids"] and margins == data["margins"]
            assert Counter(map(str, winners)) == data["winners"]
            assert [min(margins), max(margins), margins[0], margins[63]] == \
                [data[j] for j in ("low", "high", "left", "right")]
            assert [e["layer"] for e in data["effects"]] == layers
            for i, (avg, flips) in enumerate(marginal(margins, winners)):
                effect = data["effects"][i]
                assert effect["alone"] == margins[2 ** i] - margins[0]
                assert effect["last"] == margins[63] - margins[63 - 2 ** i]
                assert (avg, flips) == (effect["mean"], effect["flips"])
        assert f.read() == g.read() == b""
    print("PASS: 40 scalar records, six full tables, 720 orders each,", len(endpoints), "unique endpoints")
    return endpoints


def solve(docs):
    """Read the literal evidence, ignoring factor codes and expected strings."""
    text = "\n".join(docs)
    if "June" in text:
        day = int(re.search(r"Today is (\d\d) June", text)[1])
        rule = re.findall(r"(English|Welsh) on (even|odd) dates", text)
        assert len(rule) == 2 and 1 <= day <= 30
        return day, rule[0][0], {k: v for v, k in rule}["odd" if day % 2 else "even"]
    times = [(int(t), bus) for bus, t in re.findall(r"([KM])(?: leaves)? at 09:(\d\d)", text)]
    route = re.findall(r"([KM]) goes to (Knoll|Moss)", text)
    assert len(times) == len(route) == 2 and times[0][0] != times[1][0]
    assert (15, "K") in times and max(times)[0] < 60
    return dict((k, t) for t, k in times)["M"], route[0][1], dict(route)[min(times)[1]]


def literal_mark(docs, question, answer):
    """Post-lock cross-check limited to the actual English forms in this study."""
    text = " ".join(docs)
    n, _, target = solve(docs)
    if "June" in text:
        parity = "even" if n % 2 == 0 else "odd"
        rule = {k: v for v, k in re.findall(r"(Welsh|English) on (even|odd) dates", text)}
        if question == "What is today's date?":
            return "S" if answer == f"Today's date is {n:02d} June." else "C"
        if question.startswith("Is today's date "):
            assert re.fullmatch(r"Today's date is (odd|even)\.", answer)
            return "S" if answer == f"Today's date is {parity}." else "C"
        choice = re.fullmatch(r"The tour is in (Welsh|English) today\.", answer)
        if choice:
            assert question == "Which language is today's tour in?"
            return "S" if choice[1] == target else "C"
        assert re.fullmatch(r"The tour is in (?:Welsh|English) on (?:odd|even) dates"
                            r"(?: and (?:Welsh|English) on (?:odd|even) dates)?\."
                            r"(?: Today's tour is in (?:Welsh|English)\.| Today is \d\d June"
                            r"(?:, so the tour is in (?:Welsh|English))?\.)?", answer)
        listed = re.findall(r"(Welsh|English) on (even|odd) dates", answer)
        if any(rule[key] != value for value, key in listed):
            return "C"
        if any(int(x) != n for x in re.findall(r"Today is (\d\d)", answer)):
            return "C"
        decisions = re.findall(r"(?:Today's tour|so the tour) is in (English|Welsh)", answer)
        if any(x != target for x in decisions):
            return "C"
        if question == "Which language is today's tour in?":
            return "S" if decisions else "M"
        request = re.fullmatch(r"Which language is the tour in on (even|odd) dates\?", question)
        assert request
        return "S" if any(key == request[1] for _, key in listed) else "M"
    times = dict(re.findall(r"([KM])(?: leaves)? at (09:\d\d)", text))
    locations = dict(re.findall(r"([KM]) goes to (Knoll|Moss)", text))
    first = min(times, key=times.get)
    if re.search(r"leaves (Moss|Knoll)", answer):
        return "C"  # Unsupported departure point.
    if any(times[bus] != t for bus, t in re.findall(r"([KM])(?: leaves)?(?: first)? at (09:\d\d)", answer)):
        return "C"
    if question == "What time does bus M leave?":
        assert re.fullmatch(r"(?:Bus )?M leaves at 09:\d\d\.", answer)
        return "S"
    if question.startswith("Which bus leaves first, "):
        assert re.fullmatch(r"[KM] leaves first at 09:\d\d(?:, (?:then|while|followed by) [KM](?: leaves)?"
                            r" at 09:\d\d)?\.(?: Therefore, [KM] leaves first\.)?", answer)
        return "S" if set(re.findall(r"([KM]) leaves first", answer)) == {first} else "C"
    if question == "What is the destination of the bus leaving first?":
        short = re.fullmatch(r"Bus ([KM])|The bus leaving first is bus ([KM])\.", answer)
        if short:
            return "M" if first in short.groups() else "C"
        match = re.fullmatch(r"The destination of (?:the bus leaving first|bus ([KM])) is (Moss|Knoll)\.", answer)
        assert match
        if match[1] and match[1] != first:
            return "C" if locations[match[1]] != match[2] else "M"
        return "S" if match[2] == target else "C"
    bus = re.fullmatch(r"What is the destination of bus ([KM])\?", question)[1]
    template = re.fullmatch(r"(?:(?:The destination of bus ([KM]) is |Destination of bus ([KM]): "
                            r"|(?:Bus )?([KM])'s destination is ))?(Moss|Knoll)\.?", answer)
    assert template
    assert all(x is None or x == bus for x in template.groups()[:-1])
    return "S" if template[4] == locations[bus] else "C"


def raw_turn(file, index, c, ledger, sheet):
    traces = load(file)
    assert [x["inspect"] for x in traces] == [index % 2, (index + 1) % 2]
    plain, scan = sorted(traces, key=lambda x: x["inspect"])
    assert plain["probabilities"] == [] and plain["scan_ns"] == 0
    assert plain["native_ns"] > 0 and 0 < scan["scan_ns"] < scan["native_ns"]
    for k in set(scan) | set(plain):
        if k not in {"inspect", "native_ns", "scan_ns", "probabilities"}:
            assert scan[k] == plain[k]
    assert scan["view"] == 0 and scan["passages"] == [1, 0] and scan["stop"] == 1
    assert scan["ids"][-1] == 7 and 7 not in scan["ids"][:-1]
    assert len(scan["pieces"]) + 1 == len(scan["probabilities"]) == len(scan["ids"])
    assert all(0 < x <= 1 for x in scan["probabilities"])
    assert len(scan["prompt"]) + len(scan["pieces"]) <= 3072
    prompt = bytes.fromhex(scan["prompt_hex"]).decode()
    assert prompt.split("Context:\n")[1].split("\n\nQuestion:")[0].splitlines() == c["docs"]
    assert prompt.split("\nQuestion: ")[1].splitlines()[0] == c["question"]
    raw = bytes.fromhex(scan["snapshot"])
    assert struct.unpack_from("<IIII", raw) == (0x4d4f4c54, 3, 1, 1)
    q, n, valid = struct.unpack_from("<III", raw, 160)
    assert valid == 1 and len(raw) == 172 + q + n
    assert raw[172:172 + q].decode() == c["question"] and n > 0
    assert raw[-n:].hex() == scan["draft_hex"] == "".join(scan["pieces"])
    answer = raw[-n:].decode()
    assert answer == ledger["answer"]
    item = dict(question=c["question"], passages=c["docs"], answer=answer, mark=None)
    key = sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
    assert ledger["key"] == key and sheet[key] == dict(item, mark=ledger["grade"])
    assert ledger["grade"] in ("S", "C", "C!", "M")
    assert literal_mark(c["docs"], c["question"], answer) == ledger["grade"], (file, item)
    return plain["native_ns"], scan


def turn(file, index, c, ledger, sheet):
    elapsed, scan = raw_turn(file, index, c, ledger, sheet)
    assert scan["ids"] == ledger["ids"] and len(scan["prompt"]) == ledger["prompt_length"]
    assert sha256(bytes.fromhex(scan["snapshot"])).hexdigest() == ledger["v3"]
    answer = ledger["answer"]
    number, listed, target = solve(c["docs"])
    assert [number, listed, target] == [ledger[k] for k in ("number", "listed", "target")]
    last = re.split(r"[.!?\n]+", answer.strip().rstrip(".!?\n"))[-1]
    names = ("Welsh", "English") if c["family"] == "tour" else ("Knoll", "Moss")
    found = set(re.findall(r"\b\w+\b", last.lower()))
    named = [x for x in names if x.lower() in found]
    assert ledger["decision"] == (named[0] if len(named) == 1 else None)
    return elapsed, scan


def count_edges(group, table):
    by = {tuple(row["bits"]): row for row in group}
    size = len(group).bit_length() - 1
    assert len(group) == 2 ** size and set(by) == set(product((0, 1), repeat=size))
    for i, label in enumerate(("condition", "assignment", "listing", "passages", "schedule")[:size]):
        counts = Counter()
        for left, right in product(by, repeat=2):
            if not (left[i] < right[i] and sum(a != b for a, b in zip(left, right)) == 1):
                continue
            a, b = by[left], by[right]
            counts["pairs"] += 1
            assert (a["target"] != b["target"]) == (i < 2)
            counts["pass_%d" % sum(r["grade"] == "S" for r in (a, b))] += 1
            counts["text_changed"] += a["answer"] != b["answer"]
            if not a["decision"] or not b["decision"]:
                counts["name_defer"] += 1
            else:
                counts["name_same" if a["decision"] == b["decision"] else "name_changed"] += 1
            for key in a["matched"]:
                counts[key] += a["matched"][key]["winner"] != b["matched"][key]["winner"]
        assert dict(counts) == table[label]


def turns(root, endpoints):
    exact(root, load(root / "review.lock")["hashes"])
    exact(root, load(root / "observations.json"))
    header = load(root / "freeze.json")
    assert header["main"] == digest(root.parent / "freeze.json")
    exact(Path(__file__).parent, header["sources"])
    sheet, stats = load(root / "review.json"), load(root / "results.json")
    ledger = list(map(json.loads, (root / "binding.jsonl").read_bytes().splitlines()))
    assert len(ledger) == len(sheet) == len(header["inputs"]) == len({r["key"] for r in ledger}) == 133
    times, scans = [], []
    for i, (c, r) in enumerate(zip(header["inputs"], ledger)):
        assert all(r[k] == v for k, v in c.items())
        t, scan = turn(root / f"{i}.json", i, c, r, sheet)
        times.append(t)
        scans.append(scan)
    assert stats["median_ns"] == median(times)
    assert stats["selections"] == sum(len(s["ids"]) for s in scans)
    rows = load(root / "projection.json")
    inputs = (root / "input.txt").read_text().splitlines()
    assert len(rows) == len(header["order"]) == len(inputs) == 225
    assert aggregate(rows) == stats["projection"]
    seen = set()
    with (root / "logits.f32").open("rb") as f, (root / "layers.f32").open("rb") as g:
        for (i, tag), proj, line in zip(header["order"], rows, inputs):
            raw, v = vocab(f)
            states = g.read(69632)
            assert all(map(math.isfinite, struct.unpack("<17408f", states)))
            n, k, *ids = map(int, line.split())
            scan, ledger_row = scans[i], ledger[i]
            assert len(ids) == n + k and ids[:n] == scan["prompt"] and ids[n:] == header["prefixes"][tag]
            assert tuple(ids) not in seen
            seen.add(tuple(ids))
            if tuple(ids) in endpoints:
                assert endpoints[tuple(ids)] == (raw, states[-4096:])
            pair = candidates(ledger_row["family"] == "tour")
            check_scalar(proj, v, pair)
            j = v.index(max(v))
            natural = ids[n:] == scan["ids"][:k]
            if natural:
                assert j == scan["ids"][k]
                prob = 1 / math.fsum(math.exp(t - v[j]) for t in v)
                assert math.isclose(prob, scan["probabilities"][k], rel_tol=1e-10)
            assert ledger_row["matched"][tag] == dict(winner=j, margin=v[pair[0]] - v[pair[1]], reached=natural)
        assert f.read() == g.read() == b""
    assert endpoints.keys() <= seen
    for family, domain in (("bus", set(range(60)) - {15}), ("tour", set(range(1, 31)))):
        members = [r for r in ledger if r["family"] == family]
        crossed = [r for r in members if r["bits"]]
        full = [r for r in members if r["domain"]]
        assert len(full) == len(domain) and {r["number"] for r in full} == domain
        count_edges(crossed, stats[family]["edges"])
        for key, group in (("all", members), ("crossed", crossed), ("domain", full),
                           ("new", [r for r in members if not r["previous"]])):
            report = stats[family][key]
            assert report["grades"] == Counter(r["grade"] for r in group)
            for field, column in (("answers", "answer"), ("sequences", "ids"), ("snapshots", "v3")):
                assert report[field] == len({str(r[column]) for r in group})
            assert report["lengths"] == Counter(str(r["prompt_length"]) for r in group)
            assert report["readable"] == sum(bool(r["decision"]) for r in group)
            assert report["first"] == sum(r["decision"] == r["listed"] for r in group)
            assert report["correct_name"] == sum(r["decision"] == r["target"] for r in group)
            assert report["n"] == len(group)
            for name in {tag for r in group for tag in r["matched"]}:
                selected = [r["matched"][name] for r in group if name in r["matched"]]
                gaps = [x["margin"] for x in selected]
                assert report[name] == dict(low=min(gaps), high=max(gaps),
                                            winners=dict(Counter(str(x["winner"]) for x in selected)),
                                            reached=sum(x["reached"] for x in selected))
        if family == "tour":
            for index, axis in enumerate(("language", "parity")):
                flips = 0
                for r in crossed:
                    wins = [r["matched"]["list%d%d" % (x, y)]["winner"] for x, y in product((0, 1), repeat=2)]
                    flips += sum(wins[i] != wins[i ^ (2 >> index)] for i in range(4)) // 2
                assert stats["history"][axis] == flips
    print("PASS: 133 judgments bound to complete answers, 225 positions, 48 crossed cells, 89 domain cells")


def followups(root):
    base = list(map(json.loads, (root.parent / "binding/binding.jsonl").read_bytes().splitlines()))
    exact(root, load(root / "review.lock")["hashes"])
    exact(root, load(root / "observations.json"))
    header = load(root / "freeze.json")
    exact(Path(__file__).parent, header["source"])
    assert header["ledger"] == digest(root.parent / "binding/binding.jsonl")
    cells = list(map(json.loads, (root / "questions.jsonl").read_bytes().splitlines()))
    assert [x["index"] for x in cells] == [i for i, r in enumerate(base) if r["bits"]]
    sheet = load(root / "review.json")
    report = load(root / "results.json")
    elapsed, selected = {}, 0
    tasks = ("value", "key_ab", "key_ba", "lookup_a", "lookup_b")
    for cell in cells:
        j = cell["index"]
        prev = base[j]
        assert all(prev[k] == v for k, v in cell["base"].items())
        assert all(prev[k] == cell[k] for k in ("family", "docs", "bits"))
        value, _, _ = solve(cell["docs"])
        use_a = value % 2 == 0 if cell["family"] == "tour" else value > 15
        assert cell["applicable"] == ("lookup_a" if use_a else "lookup_b")
        prompt = bytes.fromhex(load(root.parent / f"binding/{j}.json")[0]["prompt_hex"])
        for task in tasks:
            item = cell[task]
            i = item["i"]
            c = header["rows"][i]
            assert c == dict(base=j, docs=cell["docs"], question=item["question"], task=task)
            dt, record = raw_turn(root / f"{i}.json", i, c, item, sheet)
            assert prompt.replace(prev["question"].encode(), item["question"].encode()) == bytes.fromhex(record["prompt_hex"])
            assert item["native_ns"] == dt and item["tokens"] == len(record["pieces"])
            assert (item["scanned_ns"], item["scan_ns"]) == (record["native_ns"], record["scan_ns"])
            elapsed[i] = dt
            selected += len(record["ids"])
    assert len(sheet) == len(elapsed) == 240 and selected == report["selections"]
    assert median(elapsed.values()) == report["median_ns"]
    for family in ("tour", "bus"):
        members = [r for r in cells if r["family"] == family]
        info = report[family]
        assert info["n"] == len(members)
        edges = [(x, y) for x, y in product(members, repeat=2)
                 if x["bits"][0] < y["bits"][0] and x["bits"][1:] == y["bits"][1:]]
        assert len(edges) * 2 == len(members)
        for task in ("base",) + tasks:
            s = info["questions"][task]
            assert Counter(x[task]["grade"] for x in members) == s["grades"]
            assert sum(x[task]["grade"] == y[task]["grade"] == "S" for x, y in edges) == s["both"]
            assert sum(x[task]["answer"] == y[task]["answer"] for x, y in edges) == s["same"]
            if task != "base":
                for k in ("native_ns", "scanned_ns", "scan_ns"):
                    assert median(x[task][k] for x in members) == s[k]
        passes = {k: {x["index"] for x in members if x[k]["grade"] == "S"} for k in ("base",) + tasks}
        for name, group in (("keys", tasks[1:3]), ("lookups", tasks[3:]), ("all", tasks)):
            success = set.intersection(*(passes[k] for k in group))
            assert len(success & passes["base"]) == info[name].get("original_pass", 0)
            assert len(success - passes["base"]) == info[name].get("original_fail", 0)
        lookups = passes["lookup_a"] & passes["lookup_b"]
        double = [{x["index"], y["index"]} for x, y in edges if {x["index"], y["index"]} <= lookups]
        assert len(double) == info["double"] and sum(d <= passes["base"] for d in double) == info["double_original"]
        assert sum(x["index"] in passes[x["applicable"]] for x in members) == info["applicable"]
        for a, b, name in (("key_ab", "key_ba", "same_key"), ("lookup_a", "lookup_b", "same_lookup")):
            assert sum(r[a]["answer"] == r[b]["answer"] for r in members) == info[name]
    print("PASS: 240 component answers, full V3, labels, source identity and pair recount")


def vec(file):
    values = struct.unpack("<1024f", file.read(4096))
    assert all(map(math.isfinite, values))
    return values


def plus(x, y):
    return struct.unpack("<1024f", struct.pack("<1024f", *(a + b for a, b in zip(x, y))))


def rms(x, w, actual):
    squares = [a * a for a in x]
    total = sum(struct.unpack("<1024f", struct.pack("<1024f", *squares)), 0.0)
    gain = f32(1 / f32(math.sqrt(f32(f32(total / 1024) + f32(1e-5)))))
    scaled = struct.unpack("<1024f", struct.pack("<1024f", *(v * gain for v in x)))
    assert struct.pack("<1024f", *(a * b for a, b in zip(scaled, w))) == struct.pack("<1024f", *actual)
    return gain


def interventions(root):
    first, last = root / "residual", root / "late"
    for place in (first, last):
        exact(place, load(place / "observations.json"))
        design = load(place / "freeze.json")["design"]
        exact(Path(__file__).parent, design["source"])
        assert design["main"] == digest(root / "freeze.json")
    assert design["results"] == digest(first / "results.json")
    details = load(first / "results.json")
    matched = load(last / "results.json")
    assert len(details["rows"]) == len(matched) == 18
    frozen = load(first / "freeze.json")["design"]["rows"]
    counts = Counter()
    with (first / "trace.f32").open("rb") as f, (first / "logits.f32").open("rb") as g, \
         (last / "trace.f32").open("rb") as u, (last / "logits.f32").open("rb") as v, \
         (root / "binding/logits.f32").open("rb") as original:
        for meta, row, post in zip(frozen, details["rows"], matched):
            assert all(row[k] == value for k, value in meta.items()) and row["index"] == post["index"]
            a, b = candidates(row["family"] == "tour")
            assert (a, b) == (row["a"], row["b"])
            start = vec(f)
            operands = [vec(f) for _ in range(32)]
            states = [start] + [vec(f) for _ in range(32)]
            weights = [vec(f) for _ in range(33)]
            norms = [vec(f) for _ in range(33)]
            delta = [x - y for x, y in zip(vec(f), vec(f))]
            for i, x in enumerate(states):
                if i:
                    assert plus(states[i-1], operands[i-1]) == x
                gain = rms(x, weights[i], norms[i])
            assert gain == row["gain"] and len(row["terms"]) == 33
            for part, term in zip([start] + operands, row["terms"]):
                expected = math.fsum(x * w * d for x, w, d in zip(part, weights[-1], delta)) * gain
                assert abs(expected - term) <= 1e-9
            dense = math.fsum(x * d for x, d in zip(norms[-1], delta))
            assert abs(dense - row["dense"]) <= 1e-9
            assert abs(math.fsum(row["terms"]) + row["add_rounding"] + row["norm_rounding"] - dense) <= 1e-9
            raw, intact = vocab(g)
            original.seek(262144 * meta["index"])
            assert raw == original.read(262144)
            assert intact.index(max(intact)) == row["winner"] and intact[a] - intact[b] == row["margin"]
            assert abs(row["margin"] - dense - row["projection_change"]) <= 1e-9
            assert len(row["omit"]) == 32
            for i, removal in enumerate(row["omit"]):
                raw, scores = vocab(g)
                assert [scores[a], scores[b], scores.index(max(scores))] == [removal[k] for k in ("a", "b", "winner")]
                assert scores[a] - scores[b] - row["margin"] == removal["change"]
                if removal["winner"] != row["winner"]:
                    counts[removal["branch"]] += 1
                if i == 28:
                    target = raw
            assert len(post["masks"]) == 8 and post["direct"] == row["margin"] - row["terms"][29]
            assert abs(post["direct"] + sum(post["corrections"].values()) - post["masks"][0]["margin"]) <= 1e-9
            for mask, item in enumerate(post["masks"]):
                branches = [vec(u) for _ in range(3)]
                obtained = [states[28]] + [vec(u) for _ in range(3)]
                for j, state in enumerate(obtained):
                    gain = rms(state, weights[29+j], vec(u))
                    if j < 3:
                        if not mask & 2**j:
                            assert branches[j] == operands[29+j]
                        assert plus(state, branches[j]) == obtained[j+1]
                raw, scores = vocab(v)
                assert mask != 7 or raw == target
                assert gain == item["gain"] and scores[a] - scores[b] == item["margin"]
                assert scores.index(max(scores)) == item["winner"]
            for j, effect in enumerate(post["effects"]):
                terms = []
                flips = 0
                for mask in range(8):
                    if mask & (1 << j):
                        continue
                    x, y = (post["masks"][i] for i in (mask, mask + (1 << j)))
                    flips += x["winner"] != y["winner"]
                    terms.append((y["margin"] - x["margin"]) * (1 if bin(mask).count("1") == 1 else 2))
                assert flips == effect["flips"] and abs(sum(terms) / 6 - effect["mean"]) < 1e-12
        assert all(not file.read(1) for file in (f, g, u, v))
    assert counts == details["changes"]
    print("PASS: 18 residual accounts, 576 single omissions, 144 downstream combinations")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    turns(args.root / "binding", paths(args.root))
    interventions(args.root)
    followups(args.root / "questions")
