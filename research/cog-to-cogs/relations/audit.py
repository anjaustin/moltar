"""Read the compact ledgers without the collectors or model. Reuse semantic grades."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def ledger(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def evidence(docs):
    route = next(s for s in docs if s.startswith("Bus ")).split()
    times = next(s for s in docs if s.startswith("On ")).split()
    routes = {route[1]: route[4].rstrip(","), route[7]: route[10].rstrip(".")}
    schedule = {times[3]: times[6], times[8]: times[10].rstrip(".")}
    assert set(routes) == set(schedule) == {"K", "M"}
    assert set(routes.values()) == {"Knoll", "Moss"} and len(set(schedule.values())) == 2
    return routes, schedule


def turns(data, root):
    assert len(data) == 1600
    assert len({(x["question"], *x["docs"]) for x in data}) == len(data)
    groups = defaultdict(dict)
    grids = defaultdict(list)
    # Deduce each key from actual question and evidence, independent of bits.
    for i, x in enumerate(data):
        assert i == x["i"] and x["grade"] in {"S", "M", "C", "C!"} and x["native_ns"] > 0
        item = dict(question=x["question"], passages=x["docs"], answer=x["answer"], mark=None)
        assert hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest() == x["key"]
        if root:
            raw = read(root / f"raw/{i}.json")
            off, on = sorted(raw, key=lambda v: v["inspect"])
            for field in ("ids", "prompt", "snapshot", "draft_hex", "stop", "pieces", "prompt_hex", "passages"):
                assert off[field] == on[field]
            assert off["native_ns"] == x["native_ns"] and off["stop"] and off["ids"][-1] == 7
            assert off["draft_hex"] == x["answer"].encode().hex() == "".join(off["pieces"])
            assert off["passages"] == [1, 0] and off["ids"].count(7) == 1
            assert bytes.fromhex(off["snapshot"])[172:] == (x["question"] + x["answer"]).encode()
            assert "\n".join(x["docs"]) + "\n\nQuestion: " + x["question"] in bytes.fromhex(off["prompt_hex"]).decode()
        if x["kind"] != "ordinary":
            continue
        routes, schedule = evidence(x["docs"])
        k, m = schedule["K"], schedule["M"]
        assert k[:3] == m[:3] and k[:2] in ("09", "11")
        panel = int(k[:2] == "11")
        route = next(s for s in x["docs"] if s.startswith("Bus "))
        time = next(s for s in x["docs"] if s.startswith("On "))
        indices = ("08", "24", "47") if not panel else ("12", "31", "53")
        q = x["question"]
        if q.startswith(("What time", "What is the destination of bus")):
            task = ("time_" if q.startswith("What time") else "route_") + q.split("bus ")[1][0]
        else:
            task = ("" if q.startswith("Which bus") else "dest_") + ("last" if "last" in q else "first")
        assert task == x["task"]
        bits = (panel, indices.index(k[-2:]), indices.index(m[-2:]), int(routes["K"] == "Moss"),
                int(route.startswith("Bus M")), int(time.split()[3] == "M"), x["docs"].index(route))
        assert list(bits) == x["bits"] and task not in groups[bits]
        groups[bits][task] = x["grade"] == "S"
        if task in ("first", "last", "dest_first", "dest_last"):
            selected = sorted(schedule, key=schedule.get, reverse="last" in task)[0]
            target = routes[selected] if task.startswith("dest") else selected
            index = (panel, task.startswith("dest"), tuple(sorted((k, m))), *bits[4:])
            grids[index].append((target, x["grade"]))
    assert len(groups) == 192 and all(len(v) == 8 for v in groups.values())
    assert len(grids) == 96
    results = {}
    alignment = Counter()
    for bits, grades in groups.items():
        if bits[4] == bits[5]:
            alt = groups[(*bits[:4], 1-bits[4], *bits[5:])]
            alignment[tuple(g["time_K"] and g["time_M"] for g in (grades, alt))] += 1
    results["both_times_aligned_opposite"] = [alignment[x, y] for x, y in product((1, 0), repeat=2)]
    results["both_times_and_comparisons"] = sum(g["time_K"] and g["time_M"] and g["first"] and g["last"]
                                               for g in groups.values())
    times, routes, order = ("time_K", "time_M"), ("route_K", "route_M"), ("first", "last")
    results["destinations_passing_0_1_2"] = {}
    for label, required in (("times", times), ("routes", routes), ("order", order),
                            ("four", times + routes), ("six", times + routes + order)):
        counts = Counter(g["dest_first"] + g["dest_last"] for g in groups.values() if all(g[k] for k in required))
        results["destinations_passing_0_1_2"][label] = [counts[i] for i in range(3)]
    for (panel, dest), name in zip(product((0, 1), repeat=2), ("09 bus", "09 destination", "11 bus", "11 destination")):
        rows = [values for key, values in grids.items() if key[:2] == (panel, dest)]
        assert len(rows) == 24 and all(len(r) == 8 for r in rows)
        assert all(sorted(Counter(v[0] for v in r).values()) == [4, 4] for r in rows)
        count = sum(all(g == "S" for _, g in r) for r in rows)
        results[name] = [count, sum(g == "S" for r in rows for _, g in r)]
        if root:
            stats = read(root / "summary.json")[str(panel)]
            assert count == stats["pairs"][("dest_" if dest else "") + "eight"]
            assert results[name][1] == sum(stats[("dest_" if dest else "") + k].get("S", 0) for k in ("first", "last"))
    return results


def placement(data, scores, extra):
    """Post hoc: distinguish the first and second departure clauses from chronological order."""
    counts = defaultdict(Counter)

    def record(group, schedule, answers, grades):
        # The introductory list names both buses before the actual departure clauses.
        labels = re.findall(r"\b[KM]\b", schedule)[-2:]
        clocks = re.findall(r"\b\d\d:\d\d\b", schedule)
        assert sorted(labels) == ["K", "M"] and len(clocks) == len(set(clocks)) == 2
        c = counts[group]
        c["setups"] += 1
        for pos, (bus, clock) in enumerate(zip(labels, clocks)):
            task = "time_" + bus
            ok = grades[task] == "S"
            c[("first", "second")[pos]] += ok
            m = re.fullmatch(r"(?:Bus )?" + bus + r" leaves at (\d\d:\d\d)\.", answers[task])
            if m:
                assert ok == (m[1] == clock)
                if not ok:
                    c["copied_other" if m[1] in clocks else "invented"] += 1
            elif not ok:
                c["other_error"] += 1

    ordinary = defaultdict(dict)
    for x in data:
        if x["kind"] == "ordinary":
            ordinary[tuple(x["docs"])][x["task"]] = x
    winners = {s["i"]: s["token"] for s in scores}
    first_ids = Counter()
    for docs, questions in ordinary.items():
        route, schedule = sorted(docs)
        aligned = route.split()[1] == schedule.split()[3]
        grades = {k: row["grade"] for k, row in questions.items()}
        record("aligned" if aligned else "opposite", schedule,
               {k: row["answer"] for k, row in questions.items()}, grades)
        if grades["time_K"] == grades["time_M"] == "S":
            pair = [winners[questions[k]["i"]] for k in ("first", "last")]
            first_ids["/".join(map(str, pair))] += 1
    for x in extra:
        schedule = x["docs"][1]
        if "unknown" not in schedule:
            record(x["platform"] + " " + x["form"], schedule, x["replies"], x["grades"])
    return dict(by_clause={k: dict(v) for k, v in sorted(counts.items())}, first_ids=dict(first_ids))


def margins(data, scores, root):
    assert len(scores) == len({x["i"] for x in scores}) == 384
    values = {}
    for i, row in enumerate(scores):
        original = data[row["i"]]
        assert row["task"] == original["task"] and row["bits"] == original["bits"]
        assert isfinite(row["runtime"]) and row["runtime_best"] == row["token"]
        if root:
            import struct
            raw = read(root / f"raw/{row['i']}.json")[0]
            assert raw["ids"][0] == row["token"]
            with (root / "scores/logits.f32").open("rb") as f:
                f.seek(262144 * i)
                raw = f.read(262144)
            assert hashlib.sha256(raw).hexdigest() == row["hash"]
            floats = struct.unpack("<65536f", raw)
            assert floats[552] - floats[554] == row["runtime"]
            assert floats.index(max(floats)) == row["token"]
        panel, k, m, *factors = row["bits"]
        values[panel, tuple(factors), k, m, row["task"]] = row["runtime"]
    assert len(values) == 384
    result = []
    for panel in range(2):
        n = passed = 0
        for setting in product((0, 1), repeat=4):
            ok = []
            for task in ("first", "last"):
                k = [values[panel, setting, i, 1, task] for i in (0, 2)]
                m = [values[panel, setting, 1, i, task] for i in (0, 2)]
                ok.extend([k[0] > k[1], m[0] < m[1]] if task == "first" else [k[0] < k[1], m[0] > m[1]])
            n += sum(ok)
            passed += all(ok)
        result.append([n, passed])
        if root:
            s = read(root / "scores/summary.json")[str(panel)]["runtime"]["counts"]
            assert [s["signed_pairs"], s["all_four"]] == result[-1]
    return result


def interventions(data, cubes, root):
    assert len(cubes) == len({tuple(c["idx"]) for c in cubes}) == 48
    result = Counter()
    if root:
        traces = ledger(root / "splice/replies.jsonl")
        assert len(traces) == 48 * 38
    for j, c in enumerate(cubes):
        low, high = [data[i] for i in c["idx"]]
        assert low["task"] == high["task"] == c["task"]
        a, b = evidence(low["docs"]), evidence(high["docs"])
        assert a[0] == b[0] == {"K": "Knoll", "M": "Moss"}
        assert [k for k in "KM" if a[1][k] != b[1][k]] == [c["bus"]]
        assert min(a[1], key=a[1].get) == max(b[1], key=b[1].get) == c["bus"]
        assert c["grades"] == [low["grade"], high["grade"]]
        seq = c["sequence"]
        assert len(seq) == 32 and c["replies"][seq[0]] == low["answer"] and c["replies"][seq[-1]] == high["answer"]
        if root:
            block = traces[j*38:j*38+38]
            ids = {}
            for r in block:
                mask = r["mask"] if r["mask"] >= 0 else 31 * r["side"]
                assert c["replies"][seq[mask]] == bytes.fromhex(r["text"]).decode()
                assert ids.setdefault(tuple(r["ids"]), seq[mask]) == seq[mask]
            assert len(ids) == len(set(seq)) == len(c["replies"])
        candidates = {x for x in range(32) if seq[x] == seq[31] and seq[x ^ 31] == seq[0]}
        least = min(bin(x).count("1") for x in candidates)
        assert set(c["minimum"]) == {x for x in candidates if bin(x).count("1") == least}
        assert c["transfers"] == (1 in candidates) and c["same"] == (seq[0] == seq[-1])
        for i in range(5):
            edges = sum(seq[x] != seq[x ^ (2**i)] for x in range(32)) // 2
            assert c["changes"][i] == edges
            observed = all(seq[x] == seq[31 if x & (1 << i) else 0] for x in range(32))
            assert (i in c["controls"]) == (observed and not c["same"])
        if c["task"] == "time_" + c["bus"] and c["grades"] == ["S", "S"] and seq[0] != seq[-1]:
            result["eligible"] += 1
            result["transfers"] += 1 in candidates
    return dict(result)


def boundary(root, cubes, scores):
    """Verify the local information available to each patched position."""
    spans = (root / "splice/spans.f32").read_bytes()
    assert len(spans) == len(cubes)*40960
    by_window, by_vector = {}, {}
    margins = {s["i"]: s["runtime"] for s in scores}
    distinct = defaultdict(set)
    contexts = defaultdict(set)
    changed = choices = 0
    for j, c in enumerate(cubes):
        block = spans[j*40960:(j+1)*40960]
        assert hashlib.sha256(block).hexdigest() == c["span"]
        contexts[c["panel"], c["listing"], c["bus"]].add(block)
        for side, i in enumerate(c["idx"]):
            tokens = read(root / f"raw/{i}.json")[0]["prompt"]
            t = c["offset"]
            assert (t, tokens[t-6 if t == 77 else t-5]) in ((77, 984), (77, 857), (84, 984), (84, 857))
            assert tokens[t-6 if t == 77 else t-5] == (984 if c["bus"] == "K" else 857)
            if i in margins:
                assert margins[i] == c["margins"][31*side]
            for p in range(5):
                key = tuple(tokens[t+p-4:t+p+1])
                begin = (5*side+p)*4096
                row = block[begin:begin+4096]
                assert by_window.setdefault(key, row) == row
                assert by_vector.setdefault(row, key) == key
                distinct[c["panel"], side, p].add(row)
        if c["task"].startswith("time_"):
            fields = [re.fullmatch(r"(?:Bus )?[KM] leaves at (\d\d:\d\d)\.", c["replies"][v])[1]
                      for v in c["sequence"]]
            assert all(x == fields[31*(m % 2)] for m, x in enumerate(fields))
        if c["task"] in ("first", "last"):
            assert len(set(c["margins"])) == 32
            for p in range(5):
                transitions = [(i, i ^ (1 << p)) for i in range(32) if i < (i ^ (1 << p))]
                n = sum(c["winners"][x] != c["winners"][y] for x, y in transitions)
                assert n == c["winner_changes"][p]
                choices += n
                changed += sum(c["margins"][x] != c["margins"][y] for x, y in transitions)
    assert len(contexts) == 8 and all(len(g) == 1 for g in contexts.values())
    assert all([len(distinct[i, j, k]) for k in range(5)] == [1, 2, 3, 3, 3]
               for i, j in product(range(2), repeat=2))

    # Exchange only the two labels in the timetable while keeping the minute
    # edit in the second clause. Compare the same mask and question each time.
    traces = ledger(root / "splice/replies.jsonl")
    second = {(c["panel"], c["task"], c["bus"]): (j, c) for j, c in enumerate(cubes) if c["offset"] == 84}
    assert len(second) == 24
    matches = {}
    for panel, task in sorted({k[:2] for k in second}):
        (u, a), (v, b) = [second[panel, task, bus] for bus in "MK"]
        assert a["span"] == b["span"]
        for i, j in zip(a["idx"], b["idx"]):
            x, y = [read(root / f"raw/{k}.json")[0]["prompt"] for k in (i, j)]
            assert len(x) == len(y)
            assert [(p, l, r) for p, (l, r) in enumerate(zip(x, y)) if l != r] == [(71, 984, 857), (79, 857, 984)]
        equal = 0
        for mask in range(32):
            left, right = [traces[38*k+2+mask] for k in (u, v)]
            assert left["mask"] == right["mask"] == mask
            assert (left["K"], left["M"]) != (right["K"], right["M"])
            equal += (left["ids"], left["text"]) == (right["ids"], right["text"])
        matches[f"{panel} {task}"] = equal
    return dict(windows=len(by_window), vectors=len(by_vector), margin_changes=changed, choice_changes=choices,
                second_clause_label_swap_matches=matches)


def phone(root):
    out = root / "device"
    elapsed = defaultdict(list)
    for i in range(32):
        for kind in ("stream", "json"):
            record = read(out / f"{i}-{kind}.json")
            if kind == "stream":
                text = "".join(e["text"] for e in record["events"][:-1])
                assert text == record["events"][-1]["result"]["response"]
                elapsed["first"].append(record["first_text_ns"])
            assert text == record["reply"]["response"] == bytes.fromhex(record["draft_hex"]).decode()
            elapsed[kind].append(record["complete_ns"])
            elapsed["outside_" + kind].append(record["complete_ns"] - record["native_ns"])
    saved = read(out / "summary.json")
    assert {k: median(v) for k, v in elapsed.items()} == saved["median_ns"]
    host = ledger(root / "splice/replies.jsonl")
    spans = (root / "splice/spans.f32").read_bytes()
    changed = []
    for i, row in enumerate(saved["cubes"]):
        assert (out / f"span{i}.f32").read_bytes() == spans[40960*i:40960*(i+1)]
        block = read(out / f"edge{i}.json")
        assert block["state"]["Thermal Status"] == "0" and block["state"]["BatteryLevelLow"] == "false"
        delta = []
        for m, v in enumerate(block["block"][2:34]):
            other = host[38*i+2+m]
            assert v["mask"] == m and v["ids"] == other["ids"] and v["text"] == other["text"]
            if (v["K"], v["M"]) != (other["K"], other["M"]):
                delta.append(m)
        assert row["same_ids"] == 32 and row["same_scores"] == 32 - len(delta)
        changed.extend((row["task"], m) for m in delta)
    return changed


def transfer(records, root):
    """Reconstruct the association from the clauses, ignoring the fixture flags."""
    assert len(records) == 70
    seen, pairs = set(), defaultdict(dict)
    decisions = defaultdict(Counter)
    questions = {
        "time_K": "What time does bus K leave?",
        "time_M": "What time does bus M leave?",
        "dest_first": "What is the destination of the bus leaving first?",
        "dest_last": "What is the destination of the bus leaving last?",
    }
    for x in records:
        platform, j = x["platform"], x["j"]
        assert platform in ("host", "phone") and (platform, j) not in seen
        seen.add((platform, j))
        a, b = x["docs"]
        route = dict(re.findall(r"([KM]) goes to (Knoll|Moss)", a))
        times = re.findall(r"\b\d\d:\d\d\b", b)
        assert sorted(route) == ["K", "M"] and set(route.values()) == {"Knoll", "Moss"}
        assert sorted(times) == ["14:06", "14:42"]
        unknown = "unknown" in b
        order = re.findall(r"\b[KM]\b", b)[-2:]
        assert set(order) == set(route)
        if platform == "phone":
            assert route["K"] == "Knoll" and order[0] == "K"
        actual = dict(zip(order, times))
        form = "unknown" if unknown else "intro" if b.startswith("Buses") else "clock" if b.startswith("At") else "original"
        assert form == x["form"]
        wanted = [route[min(actual, key=actual.get)], route[max(actual, key=actual.get)]] if not unknown else [
            "The source does not say which time belongs to which bus."] * 2
        assert x["methods"]["full"] == wanted
        assert x["methods"]["prior"] == (wanted if form == "original" else [None, None])
        for k, (name, q) in enumerate(questions.items()):
            text = x["replies"][name]
            item = dict(question=q, passages=x["docs"], answer=text, mark=None)
            h = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
            assert h == x["keys"][name] and x["grades"][name] in ("S", "C", "M", "C!")
            if root:
                raw = read(root / f"transfer/{platform}/{j}-{k}.json")
                off, on = sorted(raw, key=lambda row: row["inspect"])
                assert off["inspect"] == 0 and on["inspect"] == 1 and off["native_ns"] == x["ns"][name]
                for field in ("ids", "draft_hex", "pieces", "snapshot", "prompt", "prompt_hex"):
                    assert off[field] == on[field]
                assert text.encode().hex() == "".join(on["pieces"]) == off["draft_hex"]
                assert (q + text).encode() == bytes.fromhex(off["snapshot"])[172:] and off["ids"][-1] == 7
        extracted = {}
        for bus in "KM":
            reply = x["replies"]["time_" + bus]
            words = reply.removeprefix("Bus ").split(" ")
            if len(words) == 4 and words[:3] == [bus, "leaves", "at"] and words[3] in [t + "." for t in times]:
                extracted[words[3][:-1]] = bus
        predicted = [route[extracted[t]] for t in sorted(extracted)] if len(extracted) == 2 else [None, None]
        assert predicted == x["methods"]["component"]
        if root:
            native = read(root / f"transfer/{platform}/{j}-result.json")
            codes = [("Knoll", "Moss").index(t) if t else -1 for t in predicted]
            assert [native["first"], native["last"], native["swapped"]] == [*codes, codes[-1]]
        stats = decisions[platform, form]
        for target, got, k in zip(wanted, predicted, ("dest_first", "dest_last")):
            stats["correct" if got == target else "withheld" if got is None else "wrong"] += 1
            stats["direct"] += x["grades"][k] == "S"
        key = platform, form, tuple(sorted(route.items())), b
        match = next(iter(route)) == order[0]
        assert match not in pairs[key]
        pairs[key][match] = x["grades"]["time_K"] == x["grades"]["time_M"] == "S"
    assert len(pairs) == 35 and sum(plat == "phone" for plat, _ in seen) == 14
    for (platform, form, _, _), group in pairs.items():
        assert set(group) == {True, False}
        decisions[platform, form]["lost"] += group[True] and not group[False]
        decisions[platform, form]["gained"] += not group[True] and group[False]
    if root:
        summary = read(root / "transfer/summary.json")
        for (platform, form), counts in decisions.items():
            saved = summary[platform][form]
            for k in ("correct", "wrong", "withheld"):
                assert counts[k] == saved.get("component_" + k, 0)
            assert counts["direct"] == saved["natural_correct"]
            assert counts["lost"] == saved.get("pair_10", 0) and counts["gained"] == saved.get("pair_01", 0)
    return {" ".join(k): dict(v) for k, v in sorted(decisions.items())}


def collisions(records, platform):
    """Post hoc bound: keep the entire route, unordered times and both time replies."""
    groups = defaultdict(Counter)
    for x in records:
        if x["platform"] == platform:
            route, timetable = x["docs"]
            clocks = tuple(sorted(re.findall(r"\d\d:\d\d", timetable)))
            key = (route, clocks, x["replies"]["time_K"], x["replies"]["time_M"])
            groups[key][tuple(x["methods"]["full"])] += 1
    sizes = [sum(g.values()) for g in groups.values()]
    return dict(groups=len(groups), mixed=sum(len(g) > 1 for g in groups.values()),
                max_distinct=max(map(len, groups.values())),
                min_errors_if_complete=sum(sizes) - sum(max(g.values()) for g in groups.values()),
                max_coverage_without_error=sum(sum(g.values()) for g in groups.values() if len(g) == 1))


def check(root=None):
    data = ledger((root or HERE) / "turns.jsonl")
    sc = ledger((root / "scores" if root else HERE) / "scores.jsonl")
    cubes = ledger((root / "splice" if root else HERE) / "cubes.jsonl")
    extra = ledger((root / "transfer" if root else HERE) / "transfer.jsonl")
    measured = read(root / "device/summary.json" if root else HERE / "device.json")
    assert len(measured["timings"]) == 32 and len(measured["cubes"]) == 6
    assert measured["median_ns"] == {k: median(row[k] for row in measured["timings"])
                                    for k in ("first", "stream", "json", "outside_stream", "outside_json")}
    result = dict(eight_and_individual=turns(data, root), signs_and_groups=margins(data, sc, root),
                  edited_time=interventions(data, cubes, root), transfer=transfer(extra, root),
                  placement=placement(data, sc, extra),
                  bound={k: collisions(extra, k) for k in ("host", "phone")})
    if root:
        result.update(device_score_differences=phone(root), boundary=boundary(root, cubes, sc))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="?")
    print("PASS:", check(ap.parse_args().root))
