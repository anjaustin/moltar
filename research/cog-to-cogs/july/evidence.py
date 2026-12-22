"""Disjoint July addendum for the bedrock, slots and June evidence bundle."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ROOT = BASE / "build/cog-to-cogs/july"
PREFIX = "moltar-bedrock/"
MANIFEST = "july-inventory.json"


def digest(source):
    h = sha256()
    for part in iter(lambda: source.read(1 << 20), b""):
        h.update(part)
    return h.hexdigest()


def sha(path):
    with path.open("rb") as source:
        return digest(source)


def inventory():
    assert sha(HERE / "july.jsonl") == sha(ROOT / "july.jsonl")
    observations = json.loads((ROOT / "observations.json").read_bytes())
    files = set(observations) | {"observations.json", "review.json", "review.lock", "results.json", "july.jsonl"}
    assert {p.name for p in ROOT.iterdir() if p.name != ".DS_Store"} == files
    paths = [ROOT / n for n in files]
    paths += [p for p in HERE.iterdir() if p.name not in ("__pycache__", ".DS_Store")]
    assert all(p.is_file() and not p.is_symlink() for p in paths)
    assert all(p.suffix in {".md", ".jsonl", ".json", ".lock", ".py", ".txt", ".f32"} for p in paths)
    return {p.relative_to(BASE).as_posix(): sha(p) for p in sorted(paths)}


def pack(path):
    items = inventory()
    with zipfile.ZipFile(path, "x") as out:
        for name in [MANIFEST, *items]:
            info = zipfile.ZipInfo(PREFIX + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            if name == MANIFEST:
                out.writestr(info, json.dumps(items, indent=2, sort_keys=True) + "\n")
            else:
                with (BASE / name).open("rb") as src, out.open(info, "w") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    value = sha(path)
    with path.with_suffix(".zip.sha256").open("x") as f:
        f.write(value + "  " + path.name + "\n")
    print(len(items) + 1, "entries;", path.stat().st_size, "bytes;", value)


def check(path):
    items = inventory()
    if path is None:
        assert json.loads((BASE / MANIFEST).read_bytes()) == items
    else:
        assert path.with_suffix(".zip.sha256").read_text() == sha(path) + "  " + path.name + "\n"
        with zipfile.ZipFile(path) as z:
            assert z.namelist() == [PREFIX + n for n in [MANIFEST, *items]]
            assert json.loads(z.read(PREFIX + MANIFEST)) == items
            for name, expected in items.items():
                with z.open(PREFIX + name) as src:
                    assert digest(src) == expected, name
    for command in ([HERE / "transfer.py", "replay", ROOT], [HERE / "verify.py", ROOT],
                    [HERE / "arithmetic_check.py", ROOT],
                    ["-m", "unittest", "discover", "-s", HERE]):
        subprocess.run([sys.executable, "-IB", *command], check=True)
    print("PASS:", len(items), "hashes, replay, independent recount and controls")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "check"))
    parser.add_argument("zip", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "pack":
        if not args.zip or args.zip.suffix != ".zip":
            parser.error("Supply a new .zip path")
        pack(args.zip)
    else:
        check(args.zip)
