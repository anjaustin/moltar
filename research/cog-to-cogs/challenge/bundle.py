"""Deterministic offline evidence for the four schedule challenges."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "build/cog-to-cogs/challenge"
PREFIX = "moltar-challenge/"
MANIFEST = "inventory.json"
LOCKS = {
    "": "e3e350f59b753eb23c4f605fea7468cc9fc4bc326951a5ba5d92e865b6e683f6",
    "options": "bbf3d8462350871f8f8f586db4fc6aca8d5825bb3bab0c3c5e181ba7ca7ccd2f",
    "rows": "b7f0e4518feeeda0a65f79d5c776e2e49bb8a84a1177b2278ff1c3ef80221c96",
    "labels": "51b1b99910e029522bbc2540834eefe57b24ae553dd5b2427c9db92c7c3e1909",
}
REVIEWS = {
    "": "e5bc4b90e3efd1c4cf30fc94606eb21186de6dad6503fd093f99ef635d026551",
    "options": "535e2fb6781dfdedbb393eb75a0c74307817f373d89f94ad06d3a05a66a4d061",
    "labels": "648fdcee2a1fd9a872d20f6ad2ca1c10b4cb80270840484451aba8971ffb946d",
}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory():
    helper = RUN.parent / "natural/device.py"
    paths = {helper, HERE.parent / "june/arithmetic.py"}
    paths.update(HERE.parent / f for f in ("README.md", "REPRODUCE.md", "FINDINGS.md"))
    paths.update(ROOT / f for f in ("README.md", "ARCHITECTURE.md", "PRD.md", "COG_TO_COGS.md", "PERFORMANCE.md"))
    for name, expected in REVIEWS.items():
        assert digest(RUN / name / "review.lock") == expected
    for name, expected in LOCKS.items():
        file = RUN / name / "freeze.json"
        assert digest(file) == expected
        lock = json.loads(file.read_bytes())
        if not name:
            assert digest(helper) == lock["helper"]
        for src, h in lock["source"].items():
            path = HERE.parent / src
            assert digest(path) == h
            paths.add(path)
        table = (name or "cases") + ".jsonl"
        assert digest(HERE / table) == digest(RUN / name / table)
    for folder in (HERE, HERE.parent / "relations", RUN):
        for f in folder.rglob("*"):
            assert not f.is_symlink()
            if f.is_dir() or "__pycache__" in f.parts or f.name == ".DS_Store":
                continue
            assert f.name != "owner.json" and f.suffix in (
                ".md", ".py", ".mk", ".c", ".json", ".jsonl", ".txt", ".f32", ".lock")
            paths.add(f)
    return {str(f.relative_to(ROOT)): digest(f) for f in sorted(paths)}


def pack(path):
    table = inventory()
    with ZipFile(path, "x") as z:
        for name in (MANIFEST, *table):
            entry = ZipInfo(PREFIX + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = ZIP_DEFLATED
            raw = ((json.dumps(table, sort_keys=True, indent=2) + "\n").encode()
                   if name == MANIFEST else (ROOT / name).read_bytes())
            z.writestr(entry, raw)
    h = digest(path)
    with path.with_suffix(".zip.sha256").open("x") as f:
        f.write(h + "  " + path.name + "\n")
    print(len(table)+1, "entries;", path.stat().st_size, "bytes;", h)


def check(path):
    table = inventory()
    if path:
        assert path.with_suffix(".zip.sha256").read_text() == digest(path) + "  " + path.name + "\n"
        with ZipFile(path) as z:
            assert z.namelist() == [PREFIX + name for name in (MANIFEST, *table)]
            assert json.loads(z.read(PREFIX + MANIFEST)) == table
            for name, h in table.items():
                assert sha256(z.read(PREFIX + name)).hexdigest() == h
    else:
        assert json.loads((ROOT / MANIFEST).read_bytes()) == table
    for script in ("challenge", "options", "rows", "label_replay"):
        subprocess.run([sys.executable, "-IB", HERE / (script + ".py"), "replay", RUN], check=True)
    subprocess.run([sys.executable, "-IB", HERE / "controls.py", RUN], check=True)
    for args in ([], [RUN]):
        recount = subprocess.check_output([sys.executable, "-IB", HERE / "recount_challenge.py", *args])
        assert json.loads(recount) == json.loads((RUN / "recount.json").read_bytes())
    subprocess.run([sys.executable, "-IB", "-m", "unittest", "discover", "-s", HERE], check=True)
    print("PASS:", len(table), "hashes, four replays, controls and independent compact and raw counts")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "check"))
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "pack" and (not args.path or args.path.suffix != ".zip"):
        parser.error("pack needs a new ZIP path")
    (pack if args.mode == "pack" else check)(args.path)
