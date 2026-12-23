"""Use the original deterministic writer only on the sealed source tree."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"verification"))
from audit import ROOT, read
import bundle as writer


def verify(path, expected):
    assert path.is_file() and not path.is_symlink()
    assert sha256(path.read_bytes()).hexdigest() == expected, path


def run(raw, name, files, locks):
    assert __debug__
    for path, expected in locks.items():
        verify(raw/path, expected)
    for path, expected in read(raw/"freeze.json")["source"].items():
        verify(ROOT/path, expected)
    for path, expected in read(raw/"indexes.json")["files"].items():
        verify(raw/path, expected)
    for file in locks:
        if not file.endswith(".lock"):
            continue
        lock = raw/file
        data = read(lock)
        hashes = data.get("hashes", data)
        assert {str(p.relative_to(lock.parent)) for p in lock.parent.rglob("*.json")} == hashes.keys()
        for path, digest in hashes.items():
            verify(lock.parent/path, digest)
    if sys.argv[1:] == ["check"]:
        entries = files()
        assert (ROOT/"SHA256SUMS").read_bytes() == writer.inventory(entries)
        assert set(entries) | {"SHA256SUMS"} == {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()}
        print(len(entries), "file hashes and inventory checked")
    else:
        assert len(sys.argv) == 3 and sys.argv[1] == "pack"
        writer.NAME = "moltar-"+name+"/"
        writer.files = files
        writer.pack(Path(sys.argv[2]))
