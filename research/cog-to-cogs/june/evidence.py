"""Build a June addendum or verify it alongside the two earlier archives."""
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
ROOT = BASE / "build/cog-to-cogs/june"
PREFIX = "moltar-bedrock/"


def digest(stream):
    value = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        value.update(chunk)
    return value.hexdigest()


def sha(file):
    with file.open("rb") as src:
        return digest(src)


def inventory():
    assert sha(ROOT / "june.jsonl") == sha(HERE / "june.jsonl")
    rendered = subprocess.check_output([sys.executable, "-IB", HERE / "tables.py", ROOT])
    assert rendered == (HERE / "TABLES.md").read_bytes()
    overview = HERE.parent / "BEDROCK_RESULTS.md"
    result = {str(overview.relative_to(BASE)): sha(overview)}
    for folder in (ROOT, HERE):
        for path in sorted(folder.iterdir()):
            assert not path.is_symlink()
            if path.name in ("__pycache__", ".DS_Store"):
                continue
            assert path.is_file() and path.suffix in (".txt", ".f32", ".md", ".py", ".json", ".jsonl", ".lock")
            result[str(path.relative_to(BASE))] = sha(path)
    return result


def pack(path):
    items = inventory()
    with zipfile.ZipFile(path, "x") as z:
        for name in ["june-inventory.json"] + sorted(items):
            info = zipfile.ZipInfo(PREFIX + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            if name == "june-inventory.json":
                z.writestr(info, json.dumps(items, indent=2, sort_keys=True) + "\n")
            else:
                with (BASE / name).open("rb") as src, z.open(info, "w") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    with path.with_suffix(".zip.sha256").open("x") as output:
        output.write(sha(path) + "  " + path.name + "\n")
    print(len(items) + 1, "entries;", path.stat().st_size, "bytes;", sha(path))


def check(path):
    items = inventory()
    if path:
        assert path.with_suffix(".zip.sha256").read_text() == sha(path) + "  " + path.name + "\n"
        with zipfile.ZipFile(path) as z:
            assert z.namelist() == [PREFIX + n for n in ["june-inventory.json"] + sorted(items)]
            assert json.loads(z.read(PREFIX + "june-inventory.json")) == items
            for name, value in items.items():
                with z.open(PREFIX + name) as src:
                    assert digest(src) == value, name
    else:
        assert items == json.loads((BASE / "june-inventory.json").read_bytes())
    for argv in ([HERE / "study.py", "replay", ROOT], [HERE / "verify.py"], [HERE / "arithmetic.py", ROOT],
                 ["-m", "unittest", "discover", "-s", HERE]):
        subprocess.run([sys.executable, "-IB", *argv], check=True)
    print("PASS:", len(items), "hashes, replay, separate reader and controls")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "check"))
    parser.add_argument("zip", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "pack":
        if not args.zip:
            parser.error("Supply a new .zip path")
        pack(args.zip)
    else:
        check(args.zip)
