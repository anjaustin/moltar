"""Collect free replies and check that the observer preserved each turn."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
GEN = "LFM2-350M-Q4_0.gguf"
ENC = "LFM2-ColBERT-350M-Q4_0.gguf"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def fixtures(neighbors=False):
    cases = []
    filename = "neighbors.json" if neighbors else "families.json"
    for family in json.loads((HERE / filename).read_text()):
        name, unit, left = (family[k] for k in ("subject", "unit", "left"))
        first, second = family["labels"]
        values = family["values"]
        pairs = ((v, v+d) for v in values for d in (-1, 1)) if neighbors else itertools.permutations(values, 2)
        for total, other in pairs:
            assert not neighbors or other not in values
            right = total - left
            cases.append(dict(
                family=family, total=total, other=other,
                question=f"How many {unit} does the {name} have?",
                docs=[f"The {name} combines {left} {first} {unit} with {right} {second} {unit}.",
                      family["other"].format(other)],
                note=f"Total: {left} + {right} = {total} {unit}.\n",
            ))
    return cases


def run(args, env, stdin=None):
    result = subprocess.run(args, env=env, input=stdin, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {result.stderr[-1200:]!r}")
    return result.stdout


def index_case(case, bin_dir, data, folder, env):
    index = folder / "index"
    for i, doc in enumerate(case["docs"]):
        source = folder / "source.txt"
        source.write_text(doc)
        run([bin_dir / "moltar_rag_native", "ingest", source, index, "native", data / ENC], env)
        assert (index / f"chunk_{i}.txt").read_text().strip() == doc
    assert (index / "manifest.txt").read_text().strip() == "2"
    return index


def response(snapshot, case):
    """Read one V3 turn, including all length and validity fields."""
    data = bytes.fromhex(snapshot)
    assert struct.unpack_from("<III", data) == (0x4D4F4C54, 3, 1)
    n, m, valid = struct.unpack_from("<III", data, 32 + 128)
    assert valid == 1 and n and m and len(data) == 172 + n + m
    assert data[172:172+n].decode() == case["question"]
    return data[-m:].decode()


def text(row):
    return bytes.fromhex(row["prompt_hex"]).decode()


def validate(case, record):
    """Also usable on captured Android output, without models or binaries."""
    verb = "task" in case
    if not verb:
        stock = response(record["stock"], case)
        assert stock + "\n" == record["stdout"]
    assert record["reverse"] in (0, 1)
    assert len(record["rows"]) == 4
    arms = {}
    arm_key = "intervene" if verb else "note"
    for i, row in enumerate(record["rows"]):
        assert row["order"] == i and row["note"] == (not verb and i < 2)
        if verb:
            assert row["intervene"] == ((i >= 2) ^ record["reverse"])
            assert row["changed_at"] == -1 or (row["intervene"] and 0 <= row["changed_at"] < len(row["ids"]))
        assert row["observe"] == ((i % 2) ^ record["reverse"])
        assert 0 < row["first_ns"] <= row["complete_ns"] and row["save_ns"] > 0
        assert row["rss_bytes"] > 0
        assert sorted(row["passages"]) == [0, 1]
        docs = "".join(case["docs"][j] + "\n" for j in row["passages"])
        note = case["note"] if row["note"] else ""
        assert "\nContext:\n" + docs + note + "\nQuestion: " + case["question"] + "\n" in text(row)
        answer = response(row["snapshot"], case)
        if row["note"]:
            assert row["snapshot"] == record["stock"]
        assert 0 < len(row["ids"]) <= 96 and row["stop"] in (0, 1)
        assert row["stop"] or len(row["ids"]) == 96
        if row["observe"]:
            assert len(row["top"]) == len(row["ids"])
            output = bytearray()
            for j, choices in enumerate(row["top"]):
                assert len(choices) == len({t for t, _, _ in choices}) == 5
                assert all(math.isfinite(v) for _, v, _ in choices)
                assert choices == sorted(choices, key=lambda c: (-c[1], c[0]))
                if verb and j == row["changed_at"]:
                    assert (choices[0][0], row["ids"][j]) == (1178, 6034)
                    assert bytes.fromhex(choices[0][2]) == b" has"
                    output.extend(b" contains")
                    continue
                assert choices[0][0] == row["ids"][j]
                if j < len(row["ids"]) - row["stop"]:
                    output.extend(bytes.fromhex(choices[0][2]))
            assert output.decode() == answer
            arms[row[arm_key]] = row
        else:
            assert not row["top"]
    for row in record["rows"]:
        for key in ("ids", "stop", "snapshot", "passages", "prompt_hex", "prompt", "changed_at"):
            assert row.get(key) == arms[row[arm_key]].get(key), (key, row["order"])
    assert arms[0]["passages"] == arms[1]["passages"]
    if verb:
        a, b = arms[0], arms[1]
        assert a["prompt"] == b["prompt"] and text(a) == text(b) and "\nTotal:" not in text(a)
        j = b["changed_at"]
        prefix = f"The {case['family']['subject']} has"
        emitted = response(a["snapshot"], case)
        if j == -1:
            assert not (emitted == prefix or emitted.startswith(prefix+" "))
            for key in ("ids", "stop", "top", "snapshot"):
                assert a[key] == b[key]
        else:
            assert a["ids"][:j] == b["ids"][:j] and a["top"][:j+1] == b["top"][:j+1]
            assert b"".join(bytes.fromhex(s[0][2]) for s in a["top"][:j+1]) == prefix.encode()
        return arms
    assert text(arms[1]).replace(case["note"], "", 1) == text(arms[0])
    # A single contiguous token span must account for the note.
    short, long = (arms[i]["prompt"] for i in (0, 1))
    n = len(long) - len(short)
    assert n > 0 and any(short == long[:i] + long[i+n:] for i in range(len(short)+1))
    return arms


def pack(case, reverse, stdout, trace, read):
    record = dict(reverse=reverse, rows=[json.loads(line) for line in trace.splitlines()])
    if stdout is not None:
        record.update(stock=read("stock.v3").hex(), stdout=stdout.decode())
    for i, row in enumerate(record["rows"]):
        row["snapshot"] = read(f"{i}.v3").hex()
    validate(case, record)
    return record


def check_models(data):
    pins = (HERE.parent / "checkpoints.sh").read_text().splitlines()
    expected = dict(line.split("=") for line in pins if "_sha256=" in line)
    models = {name: sha(data / name) for name in (GEN, ENC)}
    if models != {GEN: expected["generation_sha256"], ENC: expected["colbert_sha256"]}:
        raise ValueError("Checkpoint mismatch")
    return models


def collect(args, verb_cases=None):
    data, binaries, out = (x.resolve() for x in (args.data, args.bin, args.out))
    out.mkdir(mode=0o700, parents=True)
    models = check_models(data)
    sources = ["study.py", "trace.c", "PROTOCOL.md", "families.json"]
    if verb_cases:
        sources.extend(["verb.py", "VERB.md", "verb.json"])
    elif args.neighbors:
        sources.extend(["NEIGHBORS.md", "neighbors.json"])
    meta = dict(models=models, platform=platform.platform(),
                binaries={n: sha(binaries / n) for n in ("moltar-agent", "moltar_rag_native", "cog-trace")},
                inputs={n: sha(HERE / n) for n in sources})
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    cases = verb_cases or fixtures(args.neighbors)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        base = Path(tmp)
        (base / ENC).symlink_to(data / ENC)
        (base / "moltar_rag_native").symlink_to(binaries / "moltar_rag_native")
        env = dict(os.environ, MOLTAR_RAG_BASE=tmp, TMPDIR=tmp)
        for i, case in enumerate(cases):
            folder = out / str(i)
            folder.mkdir()
            index_case(case, binaries, data, folder, env)
        for repeat in (0, 1):
            for i, case in enumerate(cases):
                if repeat and case["family"]["subject"] != "Arch":
                    continue
                folder = out / str(i)
                index = folder / "index"
                dest = folder / str(repeat)
                dest.mkdir()
                reverse = (i % 2) ^ repeat
                cmd = [binaries / "cog-trace", data / GEN, index, case["question"], dest, str(reverse)]
                stdout = None
                if verb_cases:
                    cmd.append(case["family"]["subject"])
                else:
                    stdout = run([binaries / "moltar-agent", data / GEN, "-n", "96", "--rag",
                                  "--rag-index", index, "--session", dest / "stock.v3",
                                  "--prompt", case["question"]], env)
                trace = run(cmd, env)
                (dest / "raw.jsonl").write_bytes(trace)
                record = pack(case, reverse, stdout, trace, lambda f: (dest / f).read_bytes())
                (folder / f"{repeat}.json").write_text(json.dumps(record, separators=(",", ":")) + "\n")
                print(f"Validated case {i}, block {repeat}", flush=True)
    assert all(sha(binaries / n) == h for n, h in meta["binaries"].items())
    assert all(sha(HERE / n) == h for n, h in meta["inputs"].items())
    assert models == check_models(data)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--neighbors", action="store_true", help="Use the frozen follow-up set")
    collect(parser.parse_args())
