"""Deterministic offline record. Include no private directories or corpus text."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import summary as s
sys.path.insert(0,str(s.HERE.parents[1]/"verification"))
import bundle


def paths():
    assert s.r.sha(s.OUT/"records.lock")==s.SEAL
    assert s.r.sha(s.OUT/"freeze.json")==s.FREEZE
    assert s.m.inventory()==s.r.load(s.OUT/"records.lock")
    assert s.m.sources()==s.r.load(s.OUT/"freeze.json")["source"]
    s.m.baseline()
    files={(s.HERE/k).resolve() for k in s.m.sources()}
    files.update(s.HERE/k for k in ("README.md","REPRODUCE.md","summary.py","package_context.py",
                                    "replay_context.py","results.json","examples.jsonl"))
    files.update([Path(bundle.__file__).resolve(),s.m.trial.HELPER])
    files.update(p for p in s.OUT.rglob("*") if p.is_file())
    assert all(p.resolve()==p and p.is_file() and s.r.ROOT in p.parents and
               p.name not in ("owner.json",".owner",".DS_Store") for p in files)
    return {p.relative_to(s.r.ROOT).as_posix():p for p in sorted(files)}


if __name__=="__main__":
    assert __debug__
    entries=paths()
    if sys.argv[1:]==["check"]:
        assert (s.r.ROOT/"SHA256SUMS").read_bytes()==bundle.inventory(entries)
        assert set(entries)|{"SHA256SUMS"}=={p.relative_to(s.r.ROOT).as_posix()
                                             for p in s.r.ROOT.rglob("*") if p.is_file()}
        print(len(entries),"files and hashes checked")
    else:
        assert len(sys.argv)==3 and sys.argv[1]=="pack"
        bundle.NAME="moltar-semantic-context/"
        bundle.files=lambda: entries
        bundle.pack(Path(sys.argv[2]))
