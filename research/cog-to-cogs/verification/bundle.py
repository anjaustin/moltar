"""Pack only the frozen engineering record, tests and source snapshots."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT/"build/cog-to-cogs/verification"
NAME = "moltar-verification/"


def files():
    meta = json.loads((RAW/"freeze.json").read_bytes())
    paths = {ROOT/name for name in meta["source"]}
    paths.update(p for p in HERE.iterdir() if p.suffix in (".py", ".c", ".md", ".mk", ".jsonl", ".tsv"))
    paths.update(ROOT/s for s in ("PRD.md", "PERFORMANCE.md", "README.md", "ARCHITECTURE.md",
                                  "COG_TO_COGS.md", "research/memory/test_chat.py", "research/check.sh",
                                  "research/check-model.sh", "research/checkpoints.sh"))
    paths.update(HERE.parent/s for s in ("natural.jsonl", "remedy.jsonl", "manifold.jsonl",
                                         "june/june.jsonl", "july/july.jsonl", "relations/turns.jsonl",
                                         "relations/transfer.jsonl", "challenge/cases.jsonl", "challenge/labels.jsonl"))
    extra = RAW.parent/"verification-cabins"
    paths.update(extra.glob("*.json"))
    paths.add(extra/"record.lock")
    for f in RAW.rglob("*"):
        if f.is_dir():
            continue
        assert not f.is_symlink() and f.name not in (".owner", "owner.json", ".DS_Store")
        assert f.name in ("review.lock", "seed", ".ingest.lock") or f.suffix in (".json", ".emb", ".txt")
        paths.add(f)
    return {p.relative_to(ROOT).as_posix(): p for p in sorted(paths)}


def inventory(paths):
    return "".join(sha256(p.read_bytes()).hexdigest()+"  "+k+"\n" for k, p in paths.items()).encode()


def pack(path):
    checksum = path.with_suffix(".zip.sha256")
    assert path.suffix == ".zip" and not checksum.exists()
    entries = files()
    manifest = inventory(entries)
    with zipfile.ZipFile(path, "x") as z:
        for name in [*entries, "SHA256SUMS"]:
            info = zipfile.ZipInfo(NAME+name, (2026, 12, 22, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            data = manifest if name == "SHA256SUMS" else entries[name].read_bytes()
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    h = sha256(path.read_bytes()).hexdigest()
    with checksum.open("x") as f:
        print(h+"  "+path.name, file=f)
    print(len(entries)+1, path.stat().st_size, h)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["check"]:
        entries = files()
        assert (ROOT/"SHA256SUMS").read_bytes() == inventory(entries)
        print(len(entries), "file hashes checked")
    else:
        assert len(sys.argv) == 3 and sys.argv[1] == "pack"
        pack(Path(sys.argv[2]))
