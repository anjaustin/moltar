"""Build and verify a deterministic archive without DROP or private data."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import summary_red as s
sys.path.insert(0,str(s.HERE.parents[1]/"verification"))
import bundle


def files():
    frozen=s.locked()
    paths={(s.study.z.CONTEXT/k).resolve() for k in frozen["source"]}
    paths.update((s.HERE/k).resolve() for k in frozen["red"])
    paths.update(s.HERE/k for k in ("README.md","REPRODUCE.md","test_redteam.py",
                                    "diagnostics.py","summary_red.py","reconcile_red.py",
                                    "package_red.py","replay_red.py","results.json","examples.jsonl"))
    paths.update([s.study.z.CONTEXT/"README.md",s.study.PRIOR,s.study.m.trial.HELPER,
                  Path(bundle.__file__).resolve()])
    paths.update(p for p in s.OUT.rglob("*") if p.is_file())
    assert all(p.resolve()==p and p.is_file() and s.r.ROOT in p.parents and
               p.name not in ("owner.json",".owner",".DS_Store") for p in paths)
    return {p.relative_to(s.r.ROOT).as_posix():p for p in sorted(paths)}


if __name__=="__main__":
    assert __debug__
    entries=files()
    if sys.argv[1:]==["check"]:
        assert (s.r.ROOT/"SHA256SUMS").read_bytes()==bundle.inventory(entries)
        assert set(entries)|{"SHA256SUMS"}=={p.relative_to(s.r.ROOT).as_posix()
                                             for p in s.r.ROOT.rglob("*") if p.is_file()}
        print(len(entries),"files and hashes checked")
    else:
        assert len(sys.argv)==3 and sys.argv[1]=="pack"
        bundle.NAME="moltar-semantic-red/"
        bundle.files=lambda:entries
        bundle.pack(Path(sys.argv[2]))
