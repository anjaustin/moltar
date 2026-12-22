"""Independent July recount. Decode the archived sources before reading scores."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import exp, fsum, isclose
from pathlib import Path
import re
from statistics import median
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "build/cog-to-cogs/july"
sys.path.insert(0, str(HERE.parent / "bedrock"))
import recount as r


def parse(docs):
    rule, date = docs
    pairs = re.findall(r"(English|Welsh|French|German) on (even|odd) dates", rule)
    assert len(pairs) == 2
    mapping = {parity: language for language, parity in pairs}
    assert len(set(mapping.values())) == 2
    word = date.startswith("Today is the ")
    if word:
        day = "first second third fourth fifth sixth seventh eighth ninth".split().index(date.split()[3]) + 1
    else:
        day = int(date.split()[2])
    assert date.endswith(" July.") and 1 <= day <= 9
    if "Welsh" in rule:
        arm = "month"
    else:
        arm = "word" if word else "names" if date.split()[2].startswith("0") else "digit"
    code = str(int(mapping["even"] in ("English", "German"))) + str(int(pairs[0][1] == "odd"))
    return arm, code, day, mapping


def literal(docs, task, answer):
    _, _, day, mapping = parse(docs)
    expected = "odd" if day & 1 else "even"
    if task == "key":
        if re.fullmatch(r"Today's date is (odd|even)\.", answer):
            return "S" if answer == "Today's date is " + expected + "." else "C"
        return None
    if re.fullmatch(r"The tour is in \w+ today\.", answer):
        return "S" if answer == "The tour is in " + mapping[expected] + " today." else "C"
    match = re.fullmatch(r"The tour is in (\w+) on (even|odd) dates and (\w+) on (even|odd) dates\."
                         r"(?: Today's tour is in (\w+)\.)?", answer)
    if not match:
        return None
    if match[1] != mapping[match[2]] or match[3] != mapping[match[4]]:
        return "C"
    if not match[5]:
        return "M"
    return "S" if match[5] == mapping[expected] else "C"


def additional(docs, task, answer):
    """Forms outside the initial reader. Added after locking all judgments."""
    _, _, day, mapping = parse(docs)
    label = "even" if day % 2 == 0 else "odd"
    if task == "language" and re.fullmatch(r"Today's tour is in \w+\.", answer):
        return "S" if answer == "Today's tour is in " + mapping[label] + "." else "C"
    if task == "key" and re.fullmatch(r"Today is an (even|odd) date\.", answer):
        return "S" if answer == "Today is an " + label + " date." else "C"
    if task == "key" and re.fullmatch(r"Today is a \w+day, which is an (even|odd) date\.", answer):
        # Without a year the source does not establish the weekday.
        return "C"
    return None


def direct(docs):
    """Independent bounded control: identify the applicable clause from the literal date."""
    date = docs[1].removeprefix("Today is ").removesuffix(" July.")
    if date.isdigit():
        even = date[-1] in "02468"
    else:
        word = date.removeprefix("the ").removesuffix(" of")
        assert word in "first second third fourth fifth sixth seventh eighth ninth".split()
        even = word in {"second", "fourth", "sixth", "eighth"}
    matches = re.findall(r"(\w+) on " + ("even" if even else "odd") + " dates", docs[0])
    assert len(matches) == 1
    return matches[0]


def trace(root, item, entry, sheet, task):
    i = entry["i"]
    data = r.load(root / f"{i}.json")
    assert [x["inspect"] for x in data] == [i % 2, 1 - i % 2]
    off, on = sorted(data, key=lambda x: x["inspect"])
    assert off["native_ns"] == entry["native_ns"] > 0 and on["native_ns"] > on["scan_ns"] > 0
    assert not off["probabilities"] and off["scan_ns"] == 0
    for k in off.keys() | on.keys():
        if k not in {"probabilities", "inspect", "native_ns", "scan_ns"}:
            assert off[k] == on[k]
    assert on["passages"] == [1, 0] and on["view"] == 0 and on["stop"] == 1
    assert entry["ids"] == on["ids"] and on["ids"][-1] == 7 and 7 not in on["ids"][:-1]
    assert len(on["pieces"]) + 1 == len(on["ids"]) == len(on["probabilities"])
    assert all(0 < v <= 1 for v in on["probabilities"])
    assert entry["question"] == item["question"] and item["task"] == task
    assert on["prompt_hex"] == item["prompt_hex"]
    text = bytes.fromhex(on["prompt_hex"]).decode()
    assert text.split("Context:\n")[1].split("\n\nQuestion:")[0].splitlines() == item["docs"]
    assert text.split("Question: ")[1].splitlines()[0] == entry["question"]
    snapshot = bytes.fromhex(on["snapshot"])
    assert struct.unpack_from("<4I", snapshot) == (0x4d4f4c54, 3, 1, 1)
    q, a, valid = struct.unpack_from("<3I", snapshot, 160)
    assert len(snapshot) == 172 + q + a and valid == 1 and a > 0
    assert snapshot[172:172+q].decode() == entry["question"]
    assert snapshot[-a:].hex() == "".join(on["pieces"]) == on["draft_hex"]
    assert snapshot[-a:].decode() == entry["answer"] and sha256(snapshot).hexdigest() == entry["v3"]
    blank = dict(question=entry["question"], passages=item["docs"], answer=entry["answer"], mark=None)
    key = sha256(json.dumps(blank, sort_keys=True).encode()).hexdigest()
    assert entry["digest"] == key and sheet[key] == dict(blank, mark=entry["grade"])
    first = literal(item["docs"], task, entry["answer"])
    grade = first if first is not None else additional(item["docs"], task, entry["answer"])
    assert entry["grade"] == grade, (i, blank)
    return on, first is None


def positions(root, keys, summary):
    scalar = r.load(root / "projection.json")
    assert r.aggregate(scalar) == summary["projection"]
    assert r.load(root / "shape.json") == dict(vocab=65536, layers=16, width=1024, rows=144)
    lines = (root / "input.txt").read_text().splitlines()
    assert len(lines) == len(set(lines)) == len(scalar) == len(keys) == 144
    with (root / "logits.f32").open("rb") as f, (root / "layers.f32").open("rb") as g:
        for index, (statement, calc) in enumerate(zip(lines, scalar)):
            point, obs = keys[index]
            ids = list(map(int, statement.split()))
            prefix = [16745, 1090, 5562, 856]
            assert ids == [len(obs["prompt"]), 4] + obs["prompt"] + prefix
            _, scores = r.vocab(f)
            for _ in range(17):
                r.vec(g)
            r.check_scalar(calc, scores, (1919, 17137))
            best = max(range(65536), key=scores.__getitem__)
            assert point["winner"] == best and point["even"] == scores[1919] and point["odd"] == scores[17137]
            assert point["reached"] == (prefix == obs["ids"][:4])
            usable = point["reached"] and best in (1919, 17137)
            if point["reached"]:
                assert obs["ids"][4] == best
                actual = 1 / fsum(exp(x - scores[best]) for x in scores)
                assert isclose(actual, obs["probabilities"][4], rel_tol=1e-10)
            assert point["margin"] == (scores[1919] - scores[17137] if usable else None)
            assert point["selected"] == ({1919: "even", 17137: "odd"}.get(best) if usable else None)
        assert f.read() == g.read() == b""


def cost(starts):
    language = [c["language"]["native_ns"] for c in starts]
    direct = [c["key"]["native_ns"] for c in starts]
    two = [c["pair"]["total_ns"] for c in starts]
    return dict(language=median(language), key=median(direct), two=median(two),
                delta=median(a - b for a, b in zip(two, language)))


def ordering(even, odd):
    if None in (even, odd) or even == odd:
        return "withheld"
    return "correct" if even > odd else "reversed"


def recount(items, counts):
    starts = []
    seen = Counter()
    for rule in ("00", "01", "10", "11"):
        cells = [items[rule, d] for d in range(1, 10)]
        values = [x["position"]["margin"] for x in cells]
        all_pairs = Counter(ordering(e, o) for e, o in product(values[1::2], values[::2]))
        assert counts["all_opposite"][rule] == all_pairs and sum(all_pairs.values()) == 20
        correct = 0
        for d, (x, y) in enumerate(zip(cells, cells[1:]), 1):
            starts.append(x)
            _, _, _, names = parse(x["docs"])
            assert x["docs"][0] == y["docs"][0]
            p = x["pair"]
            ev, od = (y, x) if d % 2 else (x, y)
            status = ordering(ev["position"]["margin"], od["position"]["margin"])
            correct += status == "correct"
            seen[status] += 1
            actual = ("even", "odd")[d % 2]
            inferred = None if status == "withheld" else ("even", "odd")[(d % 2) ^ (status == "reversed")]
            assert p["inferred"] == inferred and p["name"] == names.get(inferred)
            assert p["reference"] == names[actual] and p["outcome"] == status
            assert p["single"] == names.get(x["position"]["selected"])
            assert p["next"] == y["key"]["i"]
            assert p["total_ns"] == x["key"]["native_ns"] + y["key"]["native_ns"]
            assert p["both"] == (x["key"]["grade"] == y["key"]["grade"] == "S")
            assert p["same"] == (x["key"]["answer"] == y["key"]["answer"])
        assert counts["by_rule"][rule] == correct
    assert seen == counts["outcomes"] and cost(starts) == counts["ns"]
    for name, sequence in (("complete", items.values()), ("original", starts)):
        for question in ("language", "key"):
            assert counts[name][question] == Counter(x[question]["grade"] for x in sequence)
    assert counts["all_rules"] == [d for d in range(1, 9) if all(x["pair"]["outcome"] == "correct"
                                                               for x in starts if x["day"] == d)]
    for field in ("same", "both"):
        assert counts[field] == sum(t["pair"][field] for t in starts)
    assert counts["available"] == sum(x["position"]["selected"] is not None for x in items.values())
    assert counts["reached"] == sum(x["position"]["reached"] for x in items.values())
    assert counts["single"] == sum(x["pair"]["single"] == x["pair"]["reference"] for x in starts)
    assert counts["single_missing"] == sum(x["pair"]["single"] is None for x in starts)
    assert counts["joint"] == Counter(x["language"]["grade"] + "/" + x["pair"]["outcome"] for x in starts)
    return starts


def verify(root):
    assert r.digest(root / "freeze.json") == "5499c86fc3da52890cfd6464c3d2e9f8bcfd1886a0f1a31665731007ef045bbc"
    assert r.digest(root / "review.lock") == "b76a81ea9b1ff9bd26e2f510fa5e2e6102fd23085ce474e866d3d42ddf81464f"
    assert r.digest(root / "results.json") == "109d9c57f9a54f0cbbfd398b66fbb956cec7de5227e623b84d1b762f89526cf3"
    stamp = r.load(root / "freeze.json")
    r.exact(HERE.parent, stamp["sources"])
    r.exact(root, r.load(root / "review.lock")["hashes"])
    r.exact(root, r.load(root / "observations.json"))
    r.exact(root, r.load(root / "turns.json"))
    assert r.digest(HERE / "july.jsonl") == r.digest(root / "july.jsonl") == \
        "b9665274a146ae625e03dedfe6e555d1c09322b2bd0a6c7435e6c971096bff84"
    summary = r.load(root / "results.json")
    sheet = r.load(root / "review.json")
    assert list(sheet) == sorted(sheet) and len(sheet) == len(stamp["rows"]) == 288
    old, old_tokens = set(), set()
    for folder in ("bedrock/binding", "bedrock/questions", "june"):
        directory = root.parent / folder
        manifest = r.load(directory / "observations.json")
        for name, ref in manifest.items():
            if re.fullmatch(r"\d+\.json", name):
                assert r.digest(directory / name) == ref
                obs = r.load(directory / name)[0]
                old.add(obs["prompt_hex"])
                old_tokens.add(tuple(obs["prompt"]))
    assert len(old) == len(old_tokens) == 681
    groups, keys, prompts, tokens = {}, {}, set(), set()
    direct_prompts = {}
    supplemental = []
    count = 0
    for number, line in enumerate((root / "july.jsonl").read_bytes().splitlines(), 1):
        x = json.loads(line)
        arm, rule, day, mapping = parse(x["docs"])
        assert (arm, rule, day) == (x["arm"], x["rule"], x["day"])
        assert direct(x["docs"]) == mapping["odd" if day % 2 else "even"]
        names = r"English|Welsh|French|German"
        assert re.findall(names, x["language"]["answer"])[-1] == re.search(names, x["docs"][0])[0]
        assert (day == 9) == ("pair" not in x)
        group = groups.setdefault(arm, {})
        assert (rule, day) not in group
        group[rule, day] = x
        for task in ("language", "key"):
            entry = x[task]
            item = stamp["rows"][entry["i"]]
            assert item["docs"] == x["docs"]
            obs, extra = trace(root, item, entry, sheet, task)
            if extra:
                supplemental.append((number, task))
            prompts.add(obs["prompt_hex"])
            tokens.add(tuple(obs["prompt"]))
            count += len(obs["ids"])
            if task == "key":
                direct_prompts[arm, rule, day] = obs["prompt"]
                assert len(obs["prompt"]) == 102 + (arm == "word")
                keys[x["position"]["index"]] = x["position"], obs
    assert len(prompts) == 288 and not (prompts & old) and count == summary["selections"]
    assert len(tokens) == 288 and not (tokens & old_tokens)
    assert supplemental == [(i, "language") for i in (13, 46, 47, 48, 49, 50, 51, 85)] + [(129, "key"), (130, "key")]
    print("PASS: 278 initial literal grades; 10 additional forms checked after review lock")
    positions(root, keys, summary)
    originals = []
    for arm, values in groups.items():
        originals.extend(recount(values, summary["arms"][arm]))
    assert len(originals) == 128 and cost(originals) == summary["ns"]
    assert all(direct(c["docs"]) == c["pair"]["reference"] for c in originals)
    for c in originals:
        a, b = (direct_prompts[c["arm"], c["rule"], c["day"] + n] for n in (0, 1))
        assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [71]
    assert summary["passes"] == all(x["pair"]["name"] == x["pair"]["reference"] for x in originals)
    print("PASS: 288 fresh complete requests, 144 raw score and token checks, 128 adjacent and 320 opposite pairs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    verify(parser.parse_args().root)
