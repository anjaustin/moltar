"""Pack one sealed visit, study scripts and replay dependencies. Exclude private files."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyze
sys.path.insert(0,str(analyze.lock.S.parent/"verification"))
import bundle

r, OUT, S, HERE = analyze.r, analyze.OUT, analyze.lock.S, analyze.HERE


def files():
    assert r.sha(OUT/"records.lock")==analyze.SEAL
    assert analyze.collect.inventory()==r.load(OUT/"records.lock")
    paths = {f for f in OUT.rglob("*") if f.is_file()}
    for folder in (S,HERE):
        paths.update(f for f in folder.iterdir() if f.is_file() and
                     (f.name=="Makefile" or f.suffix in (".py",".jsonl",".json",".md",".mk",".h",".c",".txt")))
    for name in ("implementation.json","freeze.json"):
        for key,sha in r.load(OUT/name)["source"].items():
            f = (HERE/key).resolve()
            assert r.sha(f)==sha
            paths.add(f)
    assert r.sha(analyze.collect.trial.HELPER)==analyze.collect.HELPER
    paths.update([Path(bundle.__file__).resolve(),analyze.collect.trial.HELPER])
    for f in paths:
        assert f==f.resolve() and f.is_file() and r.ROOT in f.parents
        assert f.name not in ("owner.json",".owner",".DS_Store")
    return {f.relative_to(r.ROOT).as_posix():f for f in sorted(paths)}


if __name__=="__main__":
    assert __debug__
    entries = files()
    if sys.argv[1:]==["check"]:
        assert bundle.inventory(entries)==(r.ROOT/"SHA256SUMS").read_bytes()
        assert set(entries)|{"SHA256SUMS"}=={f.relative_to(r.ROOT).as_posix()
                                             for f in r.ROOT.rglob("*") if f.is_file()}
        print(len(entries),"file hashes and inventory checked")
    else:
        assert len(sys.argv)==3 and sys.argv[1]=="pack"
        bundle.files = lambda: entries
        bundle.NAME = "moltar-semantic-identity/"
        bundle.pack(Path(sys.argv[2]))
