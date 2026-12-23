"""Self-contained offline evidence bundle for studies 19–23."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "build/cog-to-cogs/relations"
PREFIX = "moltar-relations/"
MANIFEST = "inventory.json"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def inventory():
    paths = {RUN.parent / "natural/device.py", ROOT / "research/memory/bench_http.py",
             HERE.parent / "june/arithmetic.py"}
    paths.update(ROOT / f for f in ("README.md", "COG_TO_COGS.md", "PRD.md", "PERFORMANCE.md", "ARCHITECTURE.md"))
    paths.update(HERE.parent / f for f in ("README.md", "FINDINGS.md", "REPRODUCE.md"))
    accounting = json.loads((RUN / "factor-plan.json").read_bytes())
    assert accounting["parent"] == digest(RUN / "freeze.json")
    assert all(digest(HERE.parent / f) == h for f, h in accounting["source"].items())
    for directory in (RUN, RUN / "scores", RUN / "splice", RUN / "device", RUN / "transfer"):
        lock = json.loads((directory / "freeze.json").read_bytes())
        for name, expected in lock["source"].items():
            file = HERE.parent / name
            assert digest(file) == expected
            paths.add(file)
    for subdir, name in (("", "turns"), ("scores", "scores"), ("splice", "cubes"), ("transfer", "transfer")):
        assert digest(HERE / (name + ".jsonl")) == digest(RUN / subdir / (name + ".jsonl"))
    assert digest(HERE / "device.json") == digest(RUN / "device/summary.json")
    for directory in (RUN, HERE):
        for f in directory.rglob("*"):
            assert not f.is_symlink()
            if f.is_dir() or "__pycache__" in f.parts or f.name == ".DS_Store":
                continue
            assert f.is_file() and f.suffix in (".json", ".jsonl", ".txt", ".f32", ".lock", ".md", ".py", ".mk", ".c")
            assert f.name != "owner.json"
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
            raw = (json.dumps(table, indent=2, sort_keys=True) + "\n").encode() if name == MANIFEST else (
                ROOT / name).read_bytes()
            z.writestr(entry, raw)
    h = digest(path)
    with path.with_suffix(".zip.sha256").open("x") as f:
        f.write(h + "  " + path.name + "\n")
    print(len(table) + 1, "entries;", path.stat().st_size, "bytes;", h)


def check(path):
    table = inventory()
    if path:
        assert path.with_suffix(".zip.sha256").read_text() == digest(path) + "  " + path.name + "\n"
        with ZipFile(path) as z:
            assert z.namelist() == [PREFIX + name for name in (MANIFEST, *table)]
            assert json.loads(z.read(PREFIX + MANIFEST)) == table
            for name, expected in table.items():
                assert sha256(z.read(PREFIX + name)).hexdigest() == expected
    else:
        assert json.loads((ROOT / MANIFEST).read_bytes()) == table
    for script in ("turns", "scores", "splices", "handset", "transfer"):
        subprocess.run([sys.executable, "-IB", HERE / (script + ".py"), "replay", RUN], check=True)
    factors = subprocess.check_output([sys.executable, "-IB", HERE / "factors.py"])
    assert json.loads(factors) == json.loads((RUN / "factors.json").read_bytes())
    for args in ([HERE / "rounding.py", RUN], [HERE / "audit.py", RUN], ["-m", "unittest", "discover", "-s", HERE]):
        subprocess.run([sys.executable, "-IB", *args], check=True)
    print("PASS:", len(table), "hashes, all five replays, independent reader and controls")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("pack", "check"))
    ap.add_argument("path", type=Path, nargs="?")
    args = ap.parse_args()
    if args.mode == "pack" and (not args.path or args.path.suffix != ".zip"):
        ap.error("pack requires a new ZIP path")
    (pack if args.mode == "pack" else check)(args.path)
