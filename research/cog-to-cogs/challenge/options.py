"""Study 25: controlled option order, answer review, score replay."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import challenge as c
from challenge import binding, p, turns
import recount

ORDERS = {"KM": ", K or M", "MK": ", M or K", "free": ""}
IDS = {"K": 552, "M": 554}


def plan():
    requests = []
    for j, case in enumerate(c.cases()):
        if case["form"] not in c.FORMS[:4]:
            continue
        for order, suffix in ORDERS.items():
            for task in ("first", "last"):
                q = f"Which bus leaves {task}{suffix}?"
                requests.append(dict(j=j, docs=case["docs"], task=task, order=order, question=q))
    assert len(requests) == len({(x["question"], *x["docs"]) for x in requests}) == 384
    return sorted(requests, key=lambda r: c.design.digest([r["question"], *r["docs"]]))


def target(item):
    times = dict(re.findall(r"([KM]) (?:leaves )?at (\d\d:\d\d)", item["docs"][1]))
    assert len(times) == len(set(times.values())) == 2
    return (min if item["task"] == "first" else max)(times, key=times.get), times


def literal(item, answer):
    bus, times = target(item)
    m = re.fullmatch(r"(?:Bus )?([KM]) leaves " + item["task"] +
                     r"(?: at (\d\d:\d\d))?(?:, so ([KM]))?\.?", answer)
    if m and (not m[3] or m[1] == m[3]):
        return "S" if m[1] == bus and (not m[2] or m[2] == times[bus]) else "C"
    if answer.strip(".") in ("K", "M") and answer in ("K", "M", "K.", "M."):
        return "S" if answer[0] == bus else "C"


def meta(root, lab=None):
    lock = c.check(root)
    files = [HERE / "OPTIONS.md", HERE / "options.py"]
    files += [HERE.parent / f for f in ("orientation/first.c", "orientation/Makefile", "bedrock/projection.c",
                                        "bedrock/Makefile", "bedrock/recount.py", "distinction.c", "distinction.mk")]
    value = dict(parent=p.sha(root / "freeze.json"), source=turns.sources(files), requests=plan())
    if lab:
        assert turns.build(lab) == lock["build"]["host"]
        value["tools"] = {n: p.sha(lab / "bin" / n) for n in ("first", "projection")}
    return value


def check(root, lab=None):
    lock = p.read(root / "options/freeze.json")
    assert all(lock[k] == v for k, v in meta(root, lab).items())
    return lock["requests"]


def freeze(root, lab):
    value = dict(utc=p.now(), **meta(root, lab))
    (root / "options").mkdir()
    p.save(root / "options/freeze.json", value)
    print("Frozen option experiment", p.sha(root / "options/freeze.json"))


def collect(root, lab):
    rows = check(root, lab)
    out = root / "options/raw"
    out.mkdir()
    for i, x in enumerate(rows):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            raw = p.execute([lab / "bin/cog-distinction", lab / p.GEN, x["question"], *x["docs"], tmp, str(i % 2)])
            pair = list(map(json.loads, raw.splitlines()))
            for r in pair:
                r["snapshot"] = (Path(tmp) / f"{r['inspect']}.v3").read_bytes().hex()
            p.save(out / f"{i}.json", pair)
            binding.trace(out / f"{i}.json", x, i)
    check(root, lab)
    review(root, "open")


def review(root, mode):
    folder = root / "options"
    hashes = {"freeze.json": p.sha(folder / "freeze.json")}
    blank, records = {}, []
    for i, x in enumerate(check(root)):
        f = folder / f"raw/{i}.json"
        hashes[f"raw/{i}.json"] = p.sha(f)
        trace = binding.trace(f, x, i)
        key, entry = binding.sheet_entry(x, trace["answer"])
        grade = literal(x, trace["answer"])
        if grade is None:
            blank[key] = entry
        records.append(dict(i=i, key=key, grade=grade, answer=trace["answer"], token=trace["ids"][0],
                            ns=trace["unscanned_ns"], **x))
    assert len({r["key"] for r in records}) == 384
    if mode == "open":
        p.save(folder / "observations.json", hashes)
        p.save(folder / "review.json", dict(sorted(blank.items())))
        print(len(blank), "unmatched option replies for review")
        return
    assert hashes == p.read(folder / "observations.json")
    sheet = p.read(folder / "review.json")
    assert list(sheet) == sorted(blank)
    for key, x in sheet.items():
        assert dict(x, mark=None) == blank[key] and x["mark"] in ("S", "M", "C", "C!")
    receipt = {n: p.sha(folder / n) for n in ("observations.json", "review.json")}
    if mode == "seal":
        p.save(folder / "review.lock", dict(utc=p.now(), hashes=receipt))
    assert p.read(folder / "review.lock")["hashes"] == receipt
    for x in records:
        if x["grade"] is None:
            x["grade"] = sheet[x["key"]]["mark"]
    return records


def summarize(rows, times):
    table = {(x["j"], x["order"], x["task"]): x for x in rows}
    stats = {k: Counter() for k in (*ORDERS, "exchange")}
    for j, case in times.items():
        if case["form"] not in c.FORMS[:4]:
            continue
        for order in ORDERS:
            pair = [table[j, order, k] for k in ("first", "last")]
            g = stats[order]
            both = all(x["grade"] == "S" for x in pair)
            known = case["grades"]["time_K"] == case["grades"]["time_M"] == "S"
            g.update(x["grade"] for x in pair)
            g["both"] += both
            g["both_" + case["form"]] += both
            g["known"] += known
            g["both_given_known"] += known and both
            g["both_ids"] += all(x["token"] == IDS[target(x)[0]] for x in pair)
            g["outside"] += sum(x["token"] not in IDS.values() for x in pair)
        for k in ("first", "last"):
            a, b = [table[j, o, k] for o in ("KM", "MK")]
            stats["exchange"]["id_changed"] += a["token"] != b["token"]
            stats["exchange"]["both_ids_correct"] += a["token"] == b["token"] == IDS[target(a)[0]]
        for projection in ("runtime", "dense"):
            signs = ""
            for order in ("KM", "MK"):
                first, last = [table[j, order, k] for k in ("first", "last")]
                delta = last[projection] - first[projection]
                sign = "+" if delta > 0 else "-" if delta < 0 else "0"
                signs += sign
                stats[order][projection + sign] += 1
                stats[order][projection + "_right"] += sign == ("+" if target(last)[0] == "K" else "-")
            stats["exchange"][projection + signs] += 1
    return {k: dict(v) for k, v in stats.items()}


def run_scores(root, lab, write=False):
    folder = root / "options"
    check(root, lab)
    rows = review(root, "replay")
    times = {x["j"]: x for x in map(json.loads, (root / "cases.jsonl").read_bytes().splitlines())
             if x["platform"] == "host"}
    subset = [x for x in rows if x["order"] != "free"]
    prompts, prob, payload = {}, [], []
    for x in subset:
        i = x["i"]
        trace = p.read(folder / f"raw/{i}.json")[1-i%2]
        seq = trace["prompt"]
        assert times[x["j"]]["docs"] == x["docs"] and len(seq) == 115
        prompts[x["j"], x["task"], x["order"]] = seq
        prob.append(trace["probabilities"][0])
        payload.append("115 " + " ".join(map(str, seq)) + "\n")
    assert len(prompts) == 256
    for (j, task, order), seq in prompts.items():
        opposite = prompts[j, task, order[::-1]]
        changed = [(a, b) for a, b in zip(seq, opposite) if a != b]
        assert sorted(changed) == [(857, 984), (984, 857)]
        assert sum(a != b for a, b in zip(seq, prompts[j, "last" if task == "first" else "first", order])) == 1
    raw = "".join(payload).encode()
    scores, final, scalar = [folder / f for f in ("logits.f32", "final.f32", "scalar.jsonl")]
    if write:
        assert p.execute([lab / "bin/first", lab / p.GEN, scores, final], raw) == b"256\n"
        offset = c.check(root)["build"]["host"]["gguf"]["offset"]
        values = p.execute([lab / "bin/projection", lab / p.GEN, str(offset), final, scores, "256", "1"],
                           b"552 554\n"*256)
        with scalar.open("xb") as f:
            f.write(values)
        p.save(folder / "capture.json", {f.name: p.sha(f) for f in (final, scores, scalar)})
    assert p.read(folder / "capture.json") == {f.name: p.sha(f) for f in (final, scores, scalar)}
    checks = list(map(json.loads, scalar.read_bytes().splitlines()))
    assert len(checks) == 256 and final.stat().st_size == 256*4096
    with scores.open("rb") as f:
        for record, expected, calc in zip(subset, prob, checks):
            data, logits = recount.vocab(f)
            recount.check_scalar(calc, logits, (552, 554))
            assert calc["best"] == record["token"]
            observed = 1 / math.fsum(math.exp(v - logits[record["token"]]) for v in logits)
            assert math.isclose(expected, observed, rel_tol=1e-11)
            record.update(runtime=calc["a"] - calc["b"], dense=calc["dense_a"] - calc["dense_b"],
                          hash=sha256(data).hexdigest())
        assert not f.read(1)
    summary = dict(summarize(rows, times), scalar=recount.aggregate(checks))
    data = b"".join((json.dumps(row, separators=(",", ":")) + "\n").encode() for row in rows)
    if write:
        p.save(folder / "summary.json", summary)
        with (folder / "options.jsonl").open("xb") as f:
            f.write(data)
    assert summary == p.read(folder / "summary.json") and data == (folder / "options.jsonl").read_bytes()
    print("PASS: 384 option requests, 256 score arrays and scalar checks", sha256(data).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "seal", "scores", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path)
    args = parser.parse_args()
    base = args.root.resolve()
    if args.mode in ("freeze", "collect"):
        (freeze if args.mode == "freeze" else collect)(base, args.lab.resolve())
    elif args.mode == "seal":
        review(base, "seal")
        print("Sealed option grades", p.sha(base / "options/review.lock"))
    else:
        run_scores(base, args.lab.resolve() if args.lab else None, args.mode == "scores")
