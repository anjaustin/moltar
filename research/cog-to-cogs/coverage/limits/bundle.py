"""Archive the extra regression separately from both scored trials."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from archive import ROOT, read, run

RAW = ROOT/"build/cog-to-cogs/coverage-limits"


def files():
    meta = read(RAW/"freeze.json")
    paths = {ROOT/p for p in meta["source"]}
    paths.update(p for p in HERE.iterdir() if p.suffix in (".py", ".md", ".c", ".jsonl", ".tsv"))
    paths.update(HERE.parent/p for p in ("archive.py", "reader.py", "inventory.c", "omissions.c", "checks.mk"))
    paths.update(HERE.parents[1]/"verification"/p for p in ("bundle.py", "audit.py", "pieces.py", "pieces.c"))
    paths.update((RAW.parent/"limits-cli").glob("*.json"))
    paths.add(RAW.parent/"limits-cli/records.lock")
    for name in ("coverage", "verification"):
        paths.update(HERE.parents[1]/name/p for p in ("cases.jsonl", "answers.jsonl"))
    for p in RAW.rglob("*"):
        if p.is_dir():
            continue
        assert not p.is_symlink() and p.name not in ("owner.json", ".owner")
        assert p.name in ("records.lock", ".ingest.lock") or p.suffix in (".json", ".emb", ".txt")
        paths.add(p)
    return {str(p.relative_to(ROOT)): p for p in sorted(paths)}


if __name__ == "__main__":
    run(RAW, "coverage-limits", files, {
        "freeze.json": "2047957b7419d363ab0daf19b37e274a2a5bf03e1622997813850bb317a17501",
        "records.lock": "aa61aee5cce432f7be1e03d312e861c12bab569b7f18088c15e11f2b512fa578",
        "../limits-cli/records.lock": "b49cebd31e21d78af028bf0b55626f666ab31335da59bcd3f1d51dc8a3af4667",
    })
