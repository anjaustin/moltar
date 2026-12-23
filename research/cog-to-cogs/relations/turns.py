"""Lock one study before collecting natural chat turns; seal a separate review."""
import argparse
from pathlib import Path
import json
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bedrock")]
import binding
import design
import pathstudy as p


def sources(names):
    return {str(f.relative_to(HERE.parent)): p.sha(f) for f in names}


def spec():
    files = [HERE / n for n in ("PROTOCOL.md", "design.py", "turns.py")]
    files += [HERE.parent / n for n in ("bedrock/pathstudy.py", "bedrock/binding.py",
                                        "distinction.c", "distinction.mk", "manifold.c")]
    return dict(source=sources(files), rows=design.plan())


def build(lab):
    assert sys.byteorder == "little"
    assert p.execute(["git", "-C", p.RUNTIME, "rev-parse", "HEAD"]).decode().strip() == p.REV
    assert not p.execute(["git", "-C", p.RUNTIME, "status", "--porcelain"])
    root = HERE.parents[2]
    tree = p.execute(["git", "-C", root, "rev-parse", "HEAD"]).decode().strip()
    paths = ["research/" + s for s in ("memory", "lcvdb", "evidence", "colbert", "toolchain.mk")]
    assert not p.execute(["git", "-C", root, "status", "--porcelain", "--", *paths])
    libs = {f.name: p.sha(f) for f in sorted((lab / "host/bin").glob("lib*")) if not f.is_symlink()}
    assert any(f.startswith("libllama.") for f in libs)
    return dict(model=p.MODEL, gguf=p.directory(lab / p.GEN), llama=p.REV, moltar=tree,
                libraries=libs, observer=p.sha(lab / "bin/cog-distinction"))


def freeze(out, lab):
    lock = dict(utc=p.now(), build=build(lab), **spec())
    out.mkdir(mode=0o700)
    p.save(out / "freeze.json", lock)
    print("Frozen", p.sha(out / "freeze.json"), len(lock["rows"]), "turns")


def check(out, lab=None):
    lock = p.read(out / "freeze.json")
    assert all(lock[k] == v for k, v in spec().items())
    if lab:
        assert lock["build"] == build(lab)
    return lock["rows"]


def collect(out, lab):
    rows = check(out, lab)
    (out / "raw").mkdir()
    for i, row in enumerate(rows):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            raw = p.execute([lab / "bin/cog-distinction", lab / p.GEN, row["question"],
                             *row["docs"], tmp, str(i % 2)])
            runs = list(map(json.loads, raw.splitlines()))
            for r in runs:
                r["snapshot"] = (Path(tmp) / f"{r['inspect']}.v3").read_bytes().hex()
            file = out / f"raw/{i}.json"
            p.save(file, runs)
            binding.trace(file, row, i)
    check(out, lab)
    observations, review, _ = read_raw(out, rows)
    p.save(out / "observations.json", observations)
    p.save(out / "review.json", review)
    print("Raw observations", p.sha(out / "observations.json"), len(review), "for review")


def read_raw(out, rows):
    hashes = {"freeze.json": p.sha(out / "freeze.json")}
    review, records, prompts = {}, [], set()
    for i, row in enumerate(rows):
        name = f"raw/{i}.json"
        hashes[name] = p.sha(out / name)
        r = binding.trace(out / name, row, i)
        prompts.add(tuple(r["prompt"]))
        key, entry = binding.sheet_entry(row, r["answer"])
        grade = design.literal(row, r["answer"])
        if grade is None:
            review[key] = entry
        records.append(dict(i=i, key=key, answer=r["answer"], grade=grade, native_ns=r["unscanned_ns"],
                            **row))
    assert len(prompts) == len(rows) == len({x["key"] for x in records})
    return hashes, dict(sorted(review.items())), records


def replay(out, seal=False):
    hashes, blank, records = read_raw(out, check(out))
    assert hashes == p.read(out / "observations.json")
    sheet = p.read(out / "review.json")
    assert list(blank) == list(sheet)
    for key, entry in sheet.items():
        assert dict(entry, mark=None) == blank[key] and entry["mark"] in ("S", "M", "C", "C!")
    signatures = {k: p.sha(out / k) for k in ("freeze.json", "observations.json", "review.json")}
    if seal:
        p.save(out / "review.lock", dict(utc=p.now(), hashes=signatures))
    assert p.read(out / "review.lock")["hashes"] == signatures
    for x in records:
        if x["grade"] is None:
            x["grade"] = sheet[x["key"]]["mark"]
    results = design.summarize(records)
    data = b"".join((json.dumps(x, separators=(",", ":"), ensure_ascii=False) + "\n").encode() for x in records)
    if seal:
        p.save(out / "summary.json", results)
        with (out / "turns.jsonl").open("xb") as f:
            f.write(data)
    assert p.read(out / "summary.json") == results and (out / "turns.jsonl").read_bytes() == data
    print("PASS: 1,600 paired natural turns, byte-bound grades and summaries", p.sha(out / "turns.jsonl"))
    return records


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("freeze", "collect", "seal", "replay"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--lab", type=Path)
    args = ap.parse_args()
    if args.mode in ("freeze", "collect"):
        (freeze if args.mode == "freeze" else collect)(args.out.resolve(), args.lab.resolve())
    else:
        replay(args.out.resolve(), args.mode == "seal")
