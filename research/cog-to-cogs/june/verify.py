"""Verify the June tables using prompt text, response bytes and raw score arrays."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import exp, fsum, isclose
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ROOT = BASE / "build/cog-to-cogs/june"
sys.path.insert(0, str(HERE.parent / "bedrock"))
import recount as r

LANG = {"Welsh": 31077, "English": 3979}
PARITY = {"even": 1919, "odd": 17137}
QUESTIONS = {
    "Which language is today's tour in?": "language",
    "Is today's date even or odd?": "even_first",
    "Is today's date odd or even?": "odd_first",
}
RULES = ("00", "01", "10", "11")
HISTORIES = ("exception", "faithful", "even_first", "odd_first")


def series_check(values, summary):
    even_days = sorted(v for d, v in values.items() if d % 2 == 0)
    odd_days = sorted(v for d, v in values.items() if d % 2 == 1)
    n = len(even_days)
    assert n == len(odd_days)
    higher = sum(sum(v < w for v in odd_days) for w in even_days)
    tied = sum(odd_days.count(w) for w in even_days)
    assert summary == dict(greater=higher, equal=tied, less=n * n - higher - tied,
                           sign=sum(v * (-1) ** d > 0 for d, v in values.items()),
                           zero=sum(v == 0 for v in values.values()),
                           even=[even_days[0], even_days[-1]], odd=[odd_days[0], odd_days[-1]])


def compare(cells, summary):
    calendar = defaultdict(dict)
    counts = Counter()
    for c in cells:
        day, listed, wanted = r.solve(c["docs"])
        rule = c["docs"][0]
        a = int("English on even" in rule)
        b = int(rule.index("odd") < rule.index("even"))
        code = str(a) + str(b)
        assert (day, code) == (c["day"], c["rule"]) and code not in calendar[day]
        calendar[day][code] = c
        c["listed"] = listed
        counts["both_keys"] += c["even_first"]["grade"] == c["odd_first"]["grade"] == "S"
        counts["all_three"] += all(c[t]["grade"] == "S" for t in QUESTIONS.values())
        for tag, row in c["positions"].items():
            if tag in ("exception", "faithful"):
                expected = LANG[wanted]
                orientation = 1 if "Welsh on even" in rule else -1
            else:
                expected = PARITY["odd" if day % 2 else "even"]
                orientation = 1
            row["correct"] = row["winner"] == expected
            row["orientation"] = orientation
    days = sorted(calendar)
    assert all(sorted(val) == list(RULES) for val in calendar.values())
    assert summary["n"] == len(cells)
    for key in ("both_keys", "all_three"):
        assert summary[key] == counts[key]
    groupings = defaultdict(list)
    for c in cells:
        groupings[c["day"], c["listed"]].append(c)
    assert len(groupings) == 2 * len(days) and all(len(pair) == 2 for pair in groupings.values())
    for k in QUESTIONS.values():
        items = [c[k] for c in cells]
        totals = summary["turns"][k]
        assert totals["prior"] == sum(t["prior"] for t in items)
        assert totals["grades"] == Counter(t["grade"] for t in items)
        assert totals["median_ns"] == median(t["native_ns"] for t in items)
        assert totals["selections"] == sum(len(t["ids"]) for t in items)
        assert totals["all_rules"] == sum(all(c[k]["grade"] == "S" for c in day.values())
                                          for day in calendar.values())
        assert totals["both"] == sum(all(c[k]["grade"] == "S" for c in pair) for pair in groupings.values())
        assert totals["by_rule"] == {key: sum(day[key][k]["grade"] == "S" for day in calendar.values())
                                     for key in RULES}
    target = [calendar[d]["11"]["positions"]["exception"] for d in days]
    assert summary["exception_11"] == dict(winners=[x["winner"] for x in target],
                                          wrong=[d for d, x in zip(days, target) if not x["correct"]])
    for tag in HISTORIES:
        positions = [c["positions"][tag] for c in cells]
        totals = summary["positions"][tag]
        assert Counter(str(t["winner"]) for t in positions) == totals["winners"]
        assert totals["reached"] == sum(t["reached"] for t in positions)
        assert totals["both"] == sum(all(c["positions"][tag]["correct"] for c in pair)
                                     for pair in groupings.values())
        assert totals["all_rules"] == sum(all(c["positions"][tag]["correct"] for c in day.values())
                                          for day in calendar.values())
        assert totals["by_rule"] == {key: sum(day[key]["positions"][tag]["correct"] for day in calendar.values())
                                     for key in RULES}
        for field in ("margin", "dense"):
            values = defaultdict(dict)
            for d, entries in calendar.items():
                for code, c in entries.items():
                    t = c["positions"][tag]
                    values[code][d] = t[field] * t["orientation"]
                values["mean"][d] = fsum(values[k][d] / 4 for k in RULES)
            for code, vals in values.items():
                series_check(vals, totals[field][code])


def expected_history(tag, rule):
    if tag in ("even_first", "odd_first"):
        return [16745, 1090, 5562, 856]
    if tag == "exception":
        x, first, y, second = 3979, 17137, 5271, 1919
    else:
        first, second = sorted(PARITY, key=rule.index)
        x, y = sorted(LANG, key=rule.index)
        x, first, y, second = LANG[x], PARITY[first], LANG[y], PARITY[second]
    return [1098, 4726, 856, 797, x, 884, first, 14721, 810, y, 884, second, 14721, 523,
            11268, 1090, 4726, 856, 797]


def combined(root):
    """Post-collection inventory; deduplicate complete requests and projection inputs separately."""
    turns, positions = {}, {}
    for name in ("bedrock/binding", "bedrock/questions", "slots", "june"):
        folder = root.parent / name
        for file in folder.glob("[0-9]*.json"):
            record = r.load(file)[0]
            identity = record["prompt_hex"]
            answer = tuple(record[k] for k in ("prompt", "ids", "passages", "pieces", "stop", "draft_hex", "snapshot"))
            assert turns.setdefault(identity, answer) == answer
        if name == "bedrock/questions":
            continue
        inputs = (folder / "input.txt").read_bytes().splitlines()
        projection = r.load(folder / "projection.json")
        assert len(inputs) == len(projection)
        for line, row in zip(inputs, projection):
            assert row["separate_diff"] == 0 and positions.setdefault(line, row) == row
    assert len(turns) == len({tuple(t[0]) for t in turns.values()}) == 681 and len(positions) == 981
    print("Distinct across studies 11–16:", len(turns), "natural prompts,", len(positions), "matched positions,",
          65536 * len(positions), "scores,", r.aggregate(list(positions.values()))["winner_changes"],
          "winner changes in the binary64 comparison")


def verify(root):
    assert r.digest(root / "freeze.json") == "acb76b8ae1fe1345c0e2752277ab1472f848bc6d4fdfcb08eb63d85e2de79d8e"
    assert r.digest(root / "review.lock") == "ef258ef89249f9696dc483c2fd38d608297c95ff822775a282d083aa131d3c91"
    assert r.digest(root / "results.json") == "defb10790101bb7861c66d455d684958e6908284c0c825f0159475924b2d3411"
    stamp = r.load(root / "freeze.json")
    r.exact(root.parent, stamp["parents"])
    r.exact(HERE.parent, stamp["sources"])
    r.exact(root, r.load(root / "review.lock")["hashes"])
    r.exact(root, r.load(root / "observations.json"))
    assert r.digest(root / "input.txt") == stamp["payload"]
    assert r.digest(root / "june.jsonl") == r.digest(HERE / "june.jsonl") == \
        "a5ce75679fc3202464424792803c64fa92194f640448bea28c406ee05b28d542"
    assert r.load(root / "shape.json") == dict(rows=480, vocab=65536, layers=16, width=1024)
    old = {}
    earlier = defaultdict(list)
    for path in ("bedrock/binding", "bedrock/questions", "slots"):
        folder = root.parent / path
        manifest = r.load(folder / "observations.json")
        r.exact(folder, manifest)
        for name in manifest:
            if name[:-5].isdigit() and name.endswith(".json"):
                record = r.load(folder / name)[0]
                old[record["prompt_hex"]] = record
        if "input.txt" in manifest:
            for j, line in enumerate((folder / "input.txt").read_text().splitlines()):
                earlier[line].append([path, j])
    ledger = list(map(json.loads, (root / "june.jsonl").read_bytes().splitlines()))
    assert [(v["day"], v["rule"]) for v in ledger] == list(product(range(1, 31), RULES))
    summary = r.load(root / "results.json")
    sheet = r.load(root / "review.json")
    assert sorted(sheet) == list(sheet) and len(sheet) == len(stamp["rows"]) == 360
    observed, seen, templates = {}, set(), set()
    for cell in ledger:
        assert set(cell["positions"]) == set(HISTORIES)
        for question, task in QUESTIONS.items():
            v = cell[task]
            i = v["i"]
            case = stamp["rows"][i]
            assert question == v["question"] == case["question"] and cell["docs"] == case["docs"]
            assert v["key"] not in seen and i not in observed
            seen.add(v["key"])
            t, obs = r.raw_turn(root / f"{i}.json", i, case, v, sheet)
            assert t == v["native_ns"] and obs["ids"] == v["ids"]
            assert sha256(bytes.fromhex(obs["snapshot"])).hexdigest() == v["v3"]
            assert obs["prompt"] == case["prompt"] and obs["prompt_hex"] == case["prompt_hex"]
            assert len(obs["prompt"]) == 102 and v["prior"] == (obs["prompt_hex"] in old)
            templates.add(tuple(obs["prompt"][:71] + obs["prompt"][72:]))
            if v["prior"]:
                previous = old[obs["prompt_hex"]]
                for k in ("ids", "draft_hex", "pieces", "snapshot", "prompt", "passages", "stop"):
                    assert obs[k] == previous[k]
            observed[i] = cell, obs
    assert len(templates) == 12 and len(seen) == len(observed) == 360
    assert not summary["review_differences"]
    for task in QUESTIONS.values():
        assert median(c[task]["native_ns"] for c in ledger) == summary["median_ns"][task]
    assert sum(c[t]["prior"] for c in ledger for t in QUESTIONS.values()) == 52
    scalars = r.load(root / "projection.json")
    assert r.aggregate(scalars) == summary["projection"]
    lines = (root / "input.txt").read_text().splitlines()
    assert len(lines) == len(set(lines)) == len(scalars) == len(stamp["order"]) == 480
    controls = 0
    with (root / "logits.f32").open("rb") as f, (root / "layers.f32").open("rb") as g:
        for j, (line, step, scalar) in enumerate(zip(lines, stamp["order"], scalars)):
            cell, obs = observed[step["i"]]
            tag = step["tag"]
            point = cell["positions"][tag]
            assert point["index"] == j
            prefix = expected_history(tag, cell["docs"][0])
            k = len(prefix)
            assert list(map(int, line.split())) == [102, k] + obs["prompt"] + prefix
            assert point["reached"] == (prefix == obs["ids"][:k])
            raw, v = r.vocab(f)
            vecs = g.read(69632)
            assert len(vecs) == 69632
            ids = tuple((LANG if k == 19 else PARITY).values())
            r.check_scalar(scalar, v, ids)
            assert (point["a"], point["b"]) == tuple(v[t] for t in ids)
            assert point["winner"] == scalar["best"] and point["margin"] == point["a"] - point["b"]
            assert point["dense_best"] == scalar["dense_best"] and point["dense"] == scalar["dense_a"] - scalar["dense_b"]
            if point["reached"]:
                assert obs["ids"][k] == point["winner"]
                prob = 1 / fsum(exp(z - v[obs["ids"][k]]) for z in v)
                assert isclose(obs["probabilities"][k], prob, rel_tol=1e-10)
            assert sorted(step["controls"]) == sorted(earlier.get(line, []))
            if step["controls"]:
                controls += 1
            for path, index in step["controls"]:
                for name, data in (("layers.f32", vecs), ("logits.f32", raw)):
                    with (root.parent / path / name).open("rb") as file:
                        file.seek(index * len(data))
                        assert file.read(len(data)) == data
        assert f.read() == g.read() == b""
    assert controls == 44
    compare([c for c in ledger if c["day"] in (14, 15)], summary["discovery"])
    compare([c for c in ledger if c["day"] not in (14, 15)], summary["remaining"])
    print("PASS: 360 paired answers, 52 prior prompts, 480 score rows, 44 prior positions, both date splits")
    combined(root)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", default=ROOT, nargs="?", type=Path)
    verify(parser.parse_args().root)
