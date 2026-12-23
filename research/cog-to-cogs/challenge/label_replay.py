"""Study 27: correct the scope of the token substitution assertion after collection.

The original labels.py:137 checked all occurrences of token 857. Position 6
in the invariant system prompt starts the word Moltar. Keep that program and
the entire recording unchanged. Only the contents after Context: can be renamed.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels
from labels import binding, c, p

PREFIX = "9c6b59c786f6b218769b4a9d55617608c4477662e6e8d8b006f4d5fddb2c1803"


def verify(a, b, count):
    left, right = a["prompt"], b["prompt"]
    assert len(left) == len(right)
    assert left[:52] == right[:52] and left[6:9] == [857, 8134, 788]
    assert sha256(struct.pack("<52i", *left[:52])).hexdigest() == PREFIX
    # Preserve and reproduce the precise reason for the failed assertion.
    old = [labels.RENAME.get(t, t) for t in left]
    assert [(j, x, y) for j, (x, y) in enumerate(zip(old, right)) if x != y] == [(6, 837, 857)]
    assert sum(x != y for x, y in zip(left, right)) == 2*count + 1
    original, renamed = [bytes.fromhex(x["prompt_hex"]).decode() for x in (a, b)]
    expected, n = re.subn(r"\b[KMP]\b", lambda m: "RTV"["KMP".index(m[0])], original)
    assert n == 2*count + 1 and expected == renamed


def replay(root, mode):
    out = root / "labels"
    hashes = {"freeze.json": p.sha(out / "freeze.json"), "reader": p.sha(HERE / "label_replay.py")}
    rows, prompts, blank = [], {}, {}
    for i, x in enumerate(labels.check(root)):
        file = out / f"raw/{i}.json"
        trace = binding.trace(file, x, i)
        hashes[f"raw/{i}.json"] = p.sha(file)
        prompts[labels.key(x)] = trace
        answer = trace["answer"]
        grade = c.literal("time_" + x["bus"], answer, x["times"][x["pos"]])
        h, item = binding.sheet_entry(x, answer)
        if grade is None:
            blank[h] = item
        rows.append(dict(i=i, key=h, answer=answer, grade=grade, ns=trace["unscanned_ns"], **x))
    assert len({x["key"] for x in rows}) == len(prompts) == 496
    for (form, order, times, flip, alpha, pos), trace in prompts.items():
        if not alpha:
            verify(trace, prompts[form, order, times, flip, 1, pos], len(order))
    if mode == "open":
        p.save(out / "observations.json", hashes)
        p.save(out / "review.json", dict(sorted(blank.items())))
        print("496 host pairs, 248 verified renames,", len(blank), "unmatched records to review")
        return
    assert p.read(out / "observations.json") == hashes
    sheet = p.read(out / "review.json")
    assert list(sheet) == sorted(blank)
    for k, item in sheet.items():
        assert dict(item, mark=None) == blank[k] and item["mark"] in ("S", "C", "C!", "M")
    sig = {k: p.sha(out / k) for k in ("observations.json", "review.json")}
    if mode == "seal":
        p.save(out / "review.lock", dict(utc=p.now(), hashes=sig))
    assert p.read(out / "review.lock")["hashes"] == sig
    for x in rows:
        if x["grade"] is None:
            x["grade"] = sheet[x["key"]]["mark"]
    data = b"".join((json.dumps(x, separators=(",", ":")) + "\n").encode() for x in rows)
    summary = labels.summarize(rows)
    if mode == "seal":
        p.save(out / "summary.json", summary)
        with (out / "labels.jsonl").open("xb") as f:
            f.write(data)
    assert p.read(out / "summary.json") == summary and (out / "labels.jsonl").read_bytes() == data
    print("PASS: all 248 renames in bytes and IDs, frozen scoring", sha256(data).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("open", "seal", "replay"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    replay(args.root.resolve(), args.mode)
