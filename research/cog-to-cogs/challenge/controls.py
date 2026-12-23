"""Offline checks after collection. No chat or model inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import challenge as c
from challenge import p
import rounding


def ledger(file):
    return list(map(json.loads, file.read_bytes().splitlines()))


def arithmetic(root, lab=None):
    """Reconstruct all observed candidate transitions, including the third winner, Bus."""
    out = root / "options"
    positions = [x for x in ledger(out / "options.jsonl") if x["order"] != "free"]
    scalars = ledger(out / "scalar.jsonl")
    data = out / "products.jsonl"
    if lab:
        gguf = lab / p.GEN
        assert rounding.products(out, gguf, scalars) == data.read_bytes()
        projection = lab / "bin/projection"
        assert p.sha(projection) == p.read(out / "freeze.json")["tools"]["projection"]
        offset = c.check(root)["build"]["host"]["gguf"]["offset"]
        calculated = p.execute([projection, gguf, str(offset), out / "final.f32", out / "logits.f32", "256", "1"],
                               b"552 554\n"*256)
        assert calculated == (out / "scalar.jsonl").read_bytes()
    candidates = (552, 554, 22531)
    assert {row[k] for row in scalars for k in ("best", "dense_best")} == set(candidates)
    products = ledger(data)
    assert len(positions) == len(scalars) == len(products) == 256
    margins, stats = {}, Counter()
    with (out / "logits.f32").open("rb") as f:
        for x, row, dots in zip(positions, scalars, products):
            raw, logits = rounding.a.r.vocab(f)
            assert sha256(raw).hexdigest() == x["hash"]
            terms = {i: blocks for i, *blocks in row["terms"]}
            terms[22531] = dots["extra"]
            stages = {i: rounding.a.stages(dots[str(i)], terms[i], dense, logits[i])
                      for i, dense in zip(candidates, (row["dense_a"], row["dense_b"], dots["dense"]))}
            winners = [max(candidates, key=lambda i: stages[i][k]) for k in range(4)]
            assert winners[0] == row["dense_best"] and winners[-1] == row["best"] == x["token"]
            d = [k-m for k, m in zip(stages[552], stages[554])]
            assert float(d[0]) == x["dense"] and float(d[-1]) == x["runtime"]
            for k in range(3):
                stats[f"winner_{k}"] += winners[k] != winners[k+1]
                stats[f"preference_{k}"] += (d[k] > 0) != (d[k+1] > 0)
            margins[x["j"], x["order"], x["task"]] = d
        assert not f.read(1)
    for (j, order, task), last in margins.items():
        if task == "last":
            first = margins[j, order, "first"]
            for i in range(4):
                stats[f"toward_first_option_{i}"] += (last[i] > first[i] if order == "KM" else last[i] < first[i])
                stats[f"tie_{i}"] += last[i] == first[i]
    return dict(stats)


def fields(root, lab):
    """Replay complete reports and replace them with each assignment or duplicate early values."""
    lock = c.check(root, lab)
    tools = [lab / d / "rel-join" for d in ("bin", "san")]
    assert p.sha(tools[0]) == lock["build"]["join"]
    result = Counter()
    for case in ledger(root / "cases.jsonl"):
        original = [case["replies"]["time_" + b] for b in "KM"]
        values = [("saved", original, case["methods"]["component"])]
        if case["platform"] == "host":
            for swap in (0, 1, None):
                clocks = [case["clocks"][i ^ swap if swap is not None else 0] for i in range(2)]
                fields = [f"Bus {b} leaves at {s}." for b, s in zip("KM", clocks)]
                expected = [None, None]
                if case["form"] not in ("before", "after") and swap is not None:
                    expected = list(c.NAMES[::1-2*(case["bits"][1] ^ swap)])
                values.append(("injected", fields, expected))
        for kind, replies, expected in values:
            for tool in tools:
                raw = p.execute([tool, "--fields", *case["docs"], *replies])
                c.validate_decision(json.loads(raw), expected)
                result[tool.parent.name + "_" + kind] += 1
    return dict(counts=dict(result), tools={t.parent.name: p.sha(t) for t in tools})


def selected_probabilities(root):
    """Compare the recorded greedy probabilities, stopping before unequal selections."""
    data = ledger(root / "cases.jsonl")
    records = {}
    for x in data:
        for i in range(4):
            runs = p.read(root / x["platform"] / f"{x['j']}-{i}.json")
            plain, observed = sorted(runs, key=lambda a: a["inspect"])
            assert plain["ids"] == observed["ids"] and len(observed["ids"]) == len(observed["probabilities"])
            records[x["platform"], x["form"], tuple(x["bits"]), i] = observed
    result, largest = Counter(), (0.0,)
    for (platform, form, bits, i), a in records.items():
        if form == "correct":
            b = records[platform, "reversed", bits, i]
            if a["ids"] == b["ids"]:
                result[platform + "_same_ids_after_edit"] += 1
                result[platform + "_different_initial_probability"] += a["probabilities"][0] != b["probabilities"][0]
        if platform != "phone":
            continue
        b = records["host", form, bits, i]
        assert a["prompt"] == b["prompt"]
        if a["ids"] == b["ids"]:
            result["identical_sequences"] += 1
            result["identical_probabilities"] += a["probabilities"] == b["probabilities"]
        for pos, (phone, host) in enumerate(zip(a["ids"], b["ids"])):
            if phone != host:
                break
            x, y = a["probabilities"][pos], b["probabilities"][pos]
            result["shared_selections"] += 1
            result["different_probabilities"] += x != y
            largest = max(largest, (abs(x-y), form, bits, i, pos, phone, x, y))
    return dict(result), largest


def check(root, lab=None, record=False):
    result = arithmetic(root, lab)
    receipt = root / "controls.json"
    if lab:
        native = fields(root, lab)
        if record:
            p.save(receipt, dict(utc=p.now(), native=native, arithmetic=result))
        assert p.read(receipt)["native"] == native
    saved = p.read(receipt)
    assert saved["native"]["counts"] == dict(bin_saved=184, san_saved=184, bin_injected=432, san_injected=432)
    assert saved["native"]["tools"]["bin"] == c.check(root)["build"]["join"]
    assert saved["arithmetic"] == result
    print("PASS: candidate products, numerical transitions and native control receipt", result)
    print("Recorded probabilities, matched prefixes and largest absolute change:", selected_probabilities(root))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.record and not args.lab:
        parser.error("--record needs the verified lab")
    check(args.root.resolve(), args.lab.resolve() if args.lab else None, args.record)
