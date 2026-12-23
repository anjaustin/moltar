"""Deterministic local archive, using the trial 1 zip writer."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from archive import ROOT, read, run

RAW = ROOT/"build/cog-to-cogs/coverage"


def files():
    meta = read(RAW/"freeze.json")
    paths = {ROOT/k for k in meta["source"]}
    paths.update(p for p in HERE.iterdir() if p.suffix in (".c", ".py", ".md", ".mk", ".tsv", ".jsonl"))
    paths.add(HERE/"limits/PROTOCOL.md")
    paths.add(HERE/"limits/README.md")
    paths.add(HERE/"threads/README.md")
    paths.update(HERE.parent/"verification"/s for s in ("bundle.py", "pieces.py", "pieces.c", "boundaries.c"))
    paths.update(ROOT/p for p in ("README.md", "PRD.md", "PERFORMANCE.md", "COG_TO_COGS.md",
                                   "ARCHITECTURE.md", "research/colbert/README.md"))
    for name in ("coverage-parity", "coverage-compatibility"):
        controls = RAW.parent/name
        paths.update(controls.glob("*.json"))
        paths.add(controls/"records.lock")
    for p in RAW.rglob("*"):
        if p.is_dir():
            continue
        assert p.name not in ("owner.json", ".owner") and not p.is_symlink()
        assert p.name in (".ingest.lock", "seed", "review.lock") or p.suffix in (".json", ".emb", ".txt")
        paths.add(p)
    return {str(p.relative_to(ROOT)): p for p in sorted(paths)}


if __name__ == "__main__":
    run(RAW, "coverage", files, {
        "freeze.json": "b5086448aedd76d3ed502b197c52143d08ffd91d183db159cda3ef5861fc40a3",
        "review.lock": "4993799e7d6fe83cc5edb14d68c2bcb3204fb61acb0c89f38cd238f251569beb",
        "../coverage-parity/records.lock": "42fa8a5536f950175ad58aefcc995ea454323c37cbb9643f7c813b9023651dae",
        "../coverage-compatibility/records.lock": "838e98ae0086514f86545ce866a90bc7119bfcd79385677b2107a77dc76dd334",
    })
