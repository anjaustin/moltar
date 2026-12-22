"""Deterministic study 18 addendum. Run beside the four preceding archives."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
RUN = BASE / "build/cog-to-cogs/orientation"
PREFIX = "moltar-bedrock/"
MANIFEST = "orientation-inventory.json"


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def inventory():
    assert digest(HERE / "pairs.jsonl") == digest(RUN / "pairs.jsonl")
    paths = [HERE.parent / "FINDINGS.md"]
    for folder in (RUN, HERE):
        for f in folder.iterdir():
            if f.name in ("__pycache__", ".DS_Store"):
                continue
            assert not f.is_symlink() and f.is_file()
            assert f.name == "Makefile" or f.suffix in (".md", ".py", ".c", ".json", ".jsonl", ".f32", ".txt")
            paths.append(f)
    return {f.relative_to(BASE).as_posix(): digest(f) for f in sorted(paths)}


def pack(path):
    table = inventory()
    with zipfile.ZipFile(path, "x") as archive:
        for name in (MANIFEST, *table):
            entry = zipfile.ZipInfo(PREFIX + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            data = (json.dumps(table, indent=2, sort_keys=True) + "\n").encode() if name == MANIFEST else (BASE / name).read_bytes()
            archive.writestr(entry, data)
    checksum = digest(path)
    with path.with_suffix(".zip.sha256").open("x") as f:
        f.write(checksum + "  " + path.name + "\n")
    print(len(table) + 1, "entries;", path.stat().st_size, "bytes;", checksum)


def check(path):
    table = inventory()
    if path:
        assert path.with_suffix(".zip.sha256").read_text() == digest(path) + "  " + path.name + "\n"
        with zipfile.ZipFile(path) as archive:
            assert archive.namelist() == [PREFIX + name for name in (MANIFEST, *table)]
            assert json.loads(archive.read(PREFIX + MANIFEST)) == table
            for name, expected in table.items():
                assert sha256(archive.read(PREFIX + name)).hexdigest() == expected, name
    else:
        assert json.loads((BASE / MANIFEST).read_bytes()) == table
    for args in ([HERE / "study.py", "replay", RUN], [HERE / "audit_bus.py", RUN],
                 ["-m", "unittest", "discover", "-s", HERE]):
        subprocess.run([sys.executable, "-IB", *args], check=True)
    print("PASS:", len(table), "hashes, first-token replay, separate reader and controls")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "check"))
    parser.add_argument("zip", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "pack":
        if not args.zip or args.zip.suffix != ".zip":
            parser.error("Supply a new .zip path")
        pack(args.zip)
    else:
        check(args.zip)
