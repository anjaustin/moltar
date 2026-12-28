"""Rebuild questions, grades, calibration and switch outcomes without the models."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel as d
import controls
import handset

RECORDS = d.HERE/"records"
EOS = 7
POLICIES = (*d.ARMS, "contract", "benefit")


def ledger(folder):
    files = {"maps", "baseline", "switches", "handset", "uncached", "serial"}
    files.update(f"{kind}-{name}-{seed}" for kind in ("train", "eval")
                 for name in d.TARGETS for seed in d.SEEDS)
    assert {p.stem for p in folder.glob("*.jsonl")} == files
    return "".join(f"{d.sha(folder/(k+'.jsonl'))}  {k}.jsonl\n" for k in sorted(files))


def check_maps(record, lock):
    assert record["freeze"] == lock and record["source"] == d.sha(d.HERE/"learn.py")
    ref = d.read(d.HERE.parent/"guided/records/profile.jsonl")
    assert record["frames"] == ref["frames"] and record["blocks"] == ref["blocks"]
    old = d.read(d.HERE.parent/"guided/records/calibration.jsonl")
    meta = record["meta"]
    assert meta["base"] == old["base"] and meta["freeze"] == ref["freeze"]
    assert meta["revision"] == "9921cd4d82c0e3986887aa4b376f9446729ef8a3"
    assert meta["files"] == {line.split()[1]: line.split()[0]
                             for line in (d.HERE.parent/"checkpoint.sha256").read_text().splitlines()}
    assert record["seconds"] > 0 and len(record["maps"]) == 60
    for name in d.TARGETS:
        g = record["gradients"][name]
        assert len(g) == len(record["nll"][name]) == 40
        assert all(len(row) == 64 and all(map(isfinite, row)) for row in g)
        assert all(isfinite(x) and x >= 0 for x in record["nll"][name])
        for arm in d.ARMS:
            settings = [record["maps"][f"{name}.{s}.{arm}"] for s in d.SEEDS]
            for m in settings:
                assert set(m["capture"]) == set(d.TARGETS)
                assert all(0 <= x <= 1 for x in m["capture"].values())
                assert 0 <= m["leakage"] < (1e-6 if arm == "protected" else 1)
                assert re.fullmatch("[a-f0-9]{64}", m["projection"])
            assert len({m["projection"] for m in settings}) == (1 if arm in d.ARMS[:2] else 5)


def check_fit(record, name, seed, maps):
    assert record["source"] == d.sha(d.HERE/"learn.py") and record["maps"] == maps
    assert record["names"] == [f"{name}.{seed}.{arm}" for arm in d.ARMS]
    assert record["seconds"] > 0 and re.fullmatch("[a-f0-9]{64}", record["vectors"])
    assert len(record["norms"]) == 4 and all(abs(v - .6) < 1e-5 for v in record["norms"])
    order = list(range(64))
    Random(seed).shuffle(order)
    assert len(record["steps"]) == 16
    for j, step in enumerate(record["steps"]):
        assert step["indices"] == order[4*j:4*j+4]
        assert len(step["norm"]) == len(step["length"]) == len(step["nll"]) == 4
        assert all(abs(v - .6*(j+1)/16) < 1e-6 for v in step["norm"])
        assert all(isfinite(x) and x >= 0 for x in step["length"])
        assert re.fullmatch("[a-f0-9]{64}", step["gradient"])
        assert all(len(a) == 4 and all(isfinite(x) and x >= 0 for x in a) for a in step["nll"])
        if j == 0:
            assert step["nll"] == step["nll"][:1]*4


def check_ids(seq):
    assert 0 < len(seq) <= d.CAP and EOS not in seq[:-1]
    assert seq[-1] == EOS or len(seq) == d.CAP
    assert all(type(x) is int and 0 <= x < 65536 for x in seq)


def response(row, ids, pieces):
    check_ids(ids)
    ended = ids[-1] == EOS
    text = "".join(pieces[str(x)] for x in (ids[:-1] if ended else ids))
    return dict(d.grade(row, text, ended), text=text)


def grades(rows, ids, pieces):
    assert len(ids) == len(rows)
    return [response(r, seq, pieces) for r, seq in zip(rows, ids)]


def decode(rows, run, pieces):
    assert set(run) == set(d.MODES)
    return {m: grades(rows, run[m], pieces) for m in d.MODES}


def select(frozen, edited, on):
    return {m: [y if flag else x for x, y, flag in zip(frozen[m], edited[m], on)] for m in d.MODES}


def serial_scores(folder, rows, base):
    check = d.read(folder/"uncached.jsonl")
    assert check["baseline"] == d.sha(folder/"baseline.jsonl")
    assert check["source"] == d.sha(d.HERE/"audit.py") and len(check["winners"]) == len(rows)
    serial = d.read(folder/"serial.jsonl")
    assert serial["source"] == d.sha(d.HERE/"serial.py") and serial["check"] == d.sha(folder/"uncached.jsonl")
    ids = list(base["ids"]["greedy"])
    differences = set()
    for i, (seq, winners) in enumerate(zip(ids, check["winners"])):
        assert len(seq) == len(winners) and all(0 <= x < 65536 for x in winners)
        if seq != winners:
            differences.add(str(i))
            ids[i] = serial["ids"][str(i)]
            j = next(k for k, (a, b) in enumerate(zip(seq, winners)) if a != b)
            assert ids[i][:j+1] == winners[:j+1]
    assert differences == set(serial["ids"])
    pieces = dict(base["pieces"])
    for k, v in serial["pieces"].items():
        assert pieces.setdefault(k, v) == v
    return ids, grades(rows, ids, pieces)


def phone_scores(record, rows, lock):
    assert record["freeze"] == lock and record["helper"] == handset.HELPER_SHA
    assert record["source"] == d.sha(d.HERE/"handset.py") and record["c"] == d.sha(d.HERE/"moto.c")
    assert record["revision"] == handset.LLAMA_REV and record["cleaned"] is True
    assert record["identity"] == ["2000", "devonn", "34"]
    staged = record["staged"]
    assert set(staged) == {*handset.LIBS, "fields", "questions.txt", "LFM2-350M-Q4_0.gguf"}
    assert staged["LFM2-350M-Q4_0.gguf"] == handset.GGUF_SHA
    assert staged["questions.txt"] == sha256("".join(r["prompt"]+"\n" for r in rows).encode()).hexdigest()
    assert len(record["rows"]) == len(rows) == 16 * len(record["health"])
    assert all(s["BatteryLevelLow"] == "false" and s["Thermal Status"] == "0" for s in record["health"])
    scores, pieces = [], {}
    for row, entry in zip(rows, record["rows"]):
        assert 0 < entry["first"] <= entry["elapsed"] and entry["rss_kib"] > 0
        assert 0 < len(entry["prompt"]) <= 256-d.CAP
        ids = []
        for token, hex_piece in entry["tokens"]:
            ids.append(token)
            assert pieces.setdefault(token, hex_piece) == hex_piece
        check_ids(ids)
        assert entry["ended"] == (ids[-1] == EOS)
        text = bytes.fromhex("".join(pieces[x] for x in ids if x != EOS)).decode(errors="replace")
        scores.append(dict(d.grade(row, text, entry["ended"]), text=text))
    return scores


def load(folder=RECORDS, seal=False):
    lock = d.locked()
    hashes = ledger(folder)
    path = folder/"records.sha256"
    if not seal:
        assert hashes == path.read_text()
    data = d.panels()
    rows = d.evaluation(data)
    check_maps(d.read(folder/"maps.jsonl"), lock)
    source = d.sha(d.HERE/"decode.py")
    base = d.read(folder/"baseline.jsonl")
    assert base["source"] == source and base["freeze"] == lock and base["zero_exact"] is True
    frozen = decode(rows, base["ids"], base["pieces"])
    vocab = dict(base["pieces"])
    baseline = d.sha(folder/"baseline.jsonl")
    serial_scores(folder, rows, base)
    profiles = data["profile"]
    runs, nets = {}, {}
    expected = [None]*3 + [base["ids"]]
    maps = d.sha(folder/"maps.jsonl")
    for j, name in enumerate(d.TARGETS):
        prompts = [r["prompt"] for r in profiles[name]]
        before = grades(profiles[name], base["profiles"][name], vocab)
        contract = [controls.identify(r["prompt"]) == name for r in rows]
        assert contract == [r["task"] == name for r in rows]
        for seed in d.SEEDS:
            train = folder/f"train-{name}-{seed}.jsonl"
            check_fit(d.read(train), name, seed, maps)
            run = d.read(folder/f"eval-{name}-{seed}.jsonl")
            assert run["source"] == source and run["baseline"] == baseline
            assert run["train"] == d.sha(train) and len(run["ids"]) == 4 and run["seconds"] > 0
            for key, piece in run["pieces"].items():
                assert vocab.setdefault(key, piece) == piece
            after = grades(profiles[name], run["calibration"], run["pieces"])
            net = controls.calibrate(prompts, [x["hit"] for x in before], [x["hit"] for x in after])
            assert run["net"] == net
            nets[name, seed] = net
            benefit = [controls.activate(r["prompt"], name, net) for r in rows]
            for arm, ids in zip(d.ARMS, run["ids"]):
                runs[name, arm, seed] = decode(rows, ids, run["pieces"])
            edited = runs[name, "protected", seed]
            runs[name, "contract", seed] = select(frozen, edited, contract)
            runs[name, "benefit", seed] = select(frozen, edited, benefit)
            if seed == d.SEEDS[0]:
                expected[j] = select(base["ids"], run["ids"][1], benefit)
                expected[3] = select(expected[3], run["ids"][1], contract)
    switch = d.read(folder/"switches.jsonl")
    assert switch["baseline"] == baseline and switch["source"] == source
    assert switch["token_hash"] == d.digest(expected)
    phone = d.read(folder/"handset.jsonl")
    mobile = phone_scores(phone, rows, lock)
    if seal:
        assert hashes == ledger(folder)
        with path.open("x") as f:
            f.write(hashes)
    return rows, frozen, runs, nets, mobile, phone


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=RECORDS)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    rows, frozen, runs, nets, mobile, phone = load(args.folder, args.seal)
    print("Verified", len(rows), "prompts,", len(rows)*3*61, "BF16 and", len(mobile), "Q4_0 replies.")
    print("Frozen greedy hits:", Counter(r["task"] for r, x in zip(rows, frozen["greedy"]) if x["hit"]))
    print("Ledger:", d.sha(args.folder/"records.sha256"))
