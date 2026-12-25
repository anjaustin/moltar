"""Offline checks of phone captures. This file does not import the Android helper."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import HERE, MASKS, MODELS, PASSES, TRAIN, check, commands, outputs
from prefix import (ABSENT, SHORT, block, build, digest, files, labels, load,
                    normalize, replies, save, score, vector)
from score_direct import compare, evaluate


def receipt(b, out):
    frozen = check(b, out)
    setup, record, clean = [load(out/name) for name in ("setup.json", "recorded.json", "cleanup.json")]
    assert setup["frozen"] == digest(out/"frozen.json")
    assert record["setup"] == digest(out/"setup.json")
    assert record["logs"] == files(out/"logs") and set(record["logs"]) == outputs()
    assert clean["absent"] and not (out/"owner.json").exists()
    assert clean["removed"] == {**frozen["staged"], **record["logs"]}
    for key in ("identity", "links", "names", "config"):
        assert clean["before"][key] == clean["after"][key]
    assert clean["before"]["identity"] == ["2000", "devonn", "34"]
    timings = {}
    for cmd, event in zip(commands(), record["readings"], strict=True):
        assert event["cmd"] == cmd and event["state"]["Thermal Status"] == "0"
        assert event["state"]["BatteryLevelLow"] == "false"
        assert event["elapsed_ns"] > 0 and event["peak_kib"] > 0
        key = "project" if cmd[0] == "./project" else cmd[3]
        assert key not in timings
        timings[key] = {k: event[k] for k in ("elapsed_ns", "peak_kib")}
    return dict(frozen=setup["frozen"], recorded=digest(out/"recorded.json"), setup=record["setup"],
                cleanup=digest(out/"cleanup.json"), removed=len(clean["removed"]), times=timings,
                inputs=frozen["inputs"], staged=frozen["staged"], logs=record["logs"])


def model(path):
    with path.open("rb") as f:
        vocab = block(f, "<I")[0]-1
        for _ in range(vocab):
            vector(f)
        assert block(f, "<I") == (1,) and vector(f) == () and block(f, "<I") == (0,)
        pool = [block(f, "<II") for _ in range(block(f, "<Q")[0])]
        header = path.read_bytes()[:f.tell()]
        banks = [[block(f, "<Qq") for _ in range(block(f, "<Q")[0])] for _ in range(5)]
        assert not f.read(1) and not any(banks[i] for i in (1, 3, 4))
        assert all(entries == sorted(dict(entries).items()) for entries in banks)
    counts = [sum(v != 0 for _, v in bank) for bank in banks]
    return header, banks, dict(bytes=path.stat().st_size, words=vocab, answers=0, pooled=pool,
                               attention=counts[0], opening=counts[2])


def projections(folder):
    empty, _, _ = model(folder/"blank.model")
    full, banks, _ = model(folder/"single.model")
    # Enumerate fields that contain NO word ID, independently of the C++ predicate.
    general = {0: {1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 23, 24},
               2: {4, 5, 6, 7, 8, 9, 10, 11, 26, 27, 28, 30, 31, 32}}
    for name in MASKS:
        data = bytearray(empty if name == "compact" else full)
        for i, bank in enumerate(banks):
            keep = []
            for addr, value in bank:
                if not value:
                    continue
                shared = addr >> 56 in general[i]
                groups = ({"shared", "compact"} if shared else {"word"}) | {("attention", "", "opening")[i]}
                if name in groups:
                    keep.append(pack("<Qq", addr, value))
            data += pack("<Q", len(keep))+b"".join(keep)
        assert (folder/(name+".model")).read_bytes() == data
    return {name: model(folder/(name+".model"))[2] for name in (*TRAIN, *MASKS)}


def parity(b, out):
    logs = out/"logs"
    for name, ref in TRAIN.items():
        original = b/"minimum-01/records"/ref
        for suffix in ("bin", "model", "credit"):
            assert digest(logs/(name+"."+suffix)) == digest(original/("fit."+suffix))
        for mode in ("normal", "reset"):
            assert digest(logs/f"{name}-{mode}.bin") == digest(original/(mode+".bin"))
    assert digest(logs/"blank-immediate.bin") == digest(logs/"single.bin")
    for name, control in (("neither", "blank"), ("shared", "compact"),
                          ("cells", "single"), ("cells-compact", "compact")):
        for mode in PASSES:
            assert digest(logs/f"{name}-{mode}.bin") == digest(logs/f"{control}-{mode}.bin")
    matched = 0
    with TemporaryDirectory(dir=out) as tmp:
        for cmd in commands():
            if cmd[1] != "free":
                continue
            _, mode, tape, prefix, arm, checkpoint = cmd
            dest = Path(tmp)/prefix
            subprocess.run([b/"direct-02/train/reader", mode, out/"stage"/tape, dest, arm, logs/checkpoint],
                           check=True, stdout=subprocess.DEVNULL)
            assert digest(dest.with_suffix(".bin")) == digest(logs/(prefix+".bin"))
            matched += 1
    return matched


def pairs(groups, turns, summary):
    """Check every unordered pair in one conversation, including wrong answers."""
    totals = {"content": Counter(), "new": Counter()}
    start = 0
    for group in groups:
        options = []
        for (q, gold, fresh), turn in zip(group, turns[start:start+len(group)], strict=True):
            if gold not in SHORT:
                options.append((q, gold, fresh, normalize(" ".join(turn[4])) if turn[5] else None))
        start += len(group)
        found = set()
        for (q, a, fresh, x), (r, b, novel, y) in combinations(options, 2):
            if q == r or a == b:
                continue
            for key in (("content", "new") if fresh and novel else ("content",)):
                totals[key]["eligible"] += 1
                totals[key]["matched"] += (a, b) == (x, y)
                totals[key]["exchanged"] += (a, b) == (y, x)
                if (a, b) == (x, y):
                    found.add(key)
        for key in totals:
            totals[key]["stories"] += key in found
    assert start == len(turns)
    assert totals["content"]["stories"] == summary["pair"]
    assert totals["new"]["stories"] == summary["new_pair"]
    return totals


def readouts(b, logs):
    groups = labels(b)
    train = build.dataset(b, "train")
    known = {row["story"] for row in train}
    target = build.tokens(train[0]["answers"]["input_text"][1])
    rows = build.dataset(b, "validation")
    witness = load(HERE.parent/"results.json")["witness"]["examples"][0]
    base = sum(len(row) for row in groups[:witness["story"]-1])
    stats, changes = {}, {}
    outcomes = {"normal": {}, "reset": {}}
    for name in MODELS:
        (choice,) = replies(logs/(name+"-immediate.bin"))
        line, recall, cycle, positions, answer = choice
        assert not recall and cycle == ABSENT and len(positions) == 1
        item = dict(immediate=dict(sentence=line+1, position=positions[0]+1, literal=answer == target))
        for mode in outcomes:
            path = logs/f"{name}-{mode}.bin"
            counts = score(path, groups)
            full, turns = evaluate(rows, replies(path), known, mode)
            assert all(counts[k] == full[k] for k in ("turns", "exact", "recalled", "cycle", "complete"))
            assert counts["content"] == full["content_exact"]
            assert not counts["recalled"] and not counts["cycle"] and full["units"] == counts["turns"]
            outcomes[mode][name] = turns
            item[mode] = dict(counts, evidence=full["evidence"])
            if mode == "reset":
                item["pairs"] = pairs(groups, turns, counts)
                item["original_pair"] = [turns[base+i-1][0] for i in witness["turns"]]
        stats[name] = item
    for mode, runs in outcomes.items():
        changes[mode] = {control: {name: compare(turns, runs[control]) for name, turns in runs.items()
                                    if name != control} for control in ("blank", "single")}
        changes[mode]["only_together"] = sum(s[0] and not (a[0] or o[0] or z[0]) for s, a, o, z in
            zip(*(runs[n] for n in ("single", "attention", "opening", "neither")), strict=True))
    return stats, changes


def recount(b, out):
    frozen = receipt(b, out)
    models = projections(out/"logs")
    replay = parity(b, out)
    stats, changes = readouts(b, out/"logs")
    assert receipt(b, out) == frozen
    return dict(receipt=frozen, models=models, results=stats, changes=changes, host_replays=replay,
                scorer=digest(Path(__file__)))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB recount.py BUILD_ROOT CAPTURE NEW_RESULT")
    root, folder, dest = [Path(p).resolve() for p in sys.argv[1:]]
    result = recount(root, folder)
    save(dest, result)
    for key, item in result["results"].items():
        print(key, "immediate", item["immediate"]["literal"], "normal", item["normal"]["exact"],
              "reset", item["reset"]["exact"], "pairs", item["reset"]["pair"],
              "strict", item["reset"]["new_pair"], "original", item["original_pair"])
    print("Host replays", result["host_replays"], "results", digest(dest))
