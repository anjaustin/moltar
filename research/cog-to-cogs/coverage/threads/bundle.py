"""Separate archive of the matched phone requests and frozen controls."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from archive import ROOT, read, run

RAW = ROOT/"build/cog-to-cogs/coverage-threads"


def files():
    paths = {ROOT/p for p in read(RAW/"freeze.json")["source"]}
    paths.update(p for p in HERE.iterdir() if p.suffix in (".py", ".md", ".tsv"))
    paths.update([HERE.parent/"archive.py", HERE.parents[1]/"verification/bundle.py",
                  ROOT/"research/memory/moltar_boot.sh"])
    for p in RAW.rglob("*"):
        if p.is_dir():
            continue
        assert not p.is_symlink() and p.name not in ("owner.json", ".owner")
        assert p.name in ("records.lock", "seed", ".ingest.lock") or p.suffix in (".json", ".emb", ".txt")
        paths.add(p)
    return {str(p.relative_to(ROOT)): p for p in sorted(paths)}


if __name__ == "__main__":
    run(RAW, "coverage-threads", files, {
        "freeze.json": "92f85e4c1c1841712f7adf05e3bd4c1eadba61070109d402490c21b32b746332",
        "records.lock": "b53589931b7d4ebd78b17b1d349f17312bfb3d0f7e5a9b97d25569a6555be079",
    })
