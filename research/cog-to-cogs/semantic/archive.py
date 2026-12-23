"""Create or verify the local experiment archive. Never include a private lab."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import audit
sys.path.append(str(HERE.parent/"verification"))
import bundle

r=audit.r
ROOT=r.ROOT


def files():
    _,stats=audit.compact()
    paths={p for p in HERE.iterdir() if p.is_file() and (p.name=="Makefile" or
           p.suffix in (".py",".json",".jsonl",".c",".h",".txt",".md",".mk"))}
    paths.add(HERE.parent/"verification/bundle.py")
    paths.update(HERE.parent/name for name in ("README.md","REPRODUCE.md"))
    paths.add(ROOT/"COG_TO_COGS.md")
    assert len(stats["locks"])==3
    for base,digest in zip(audit.ROOTS,stats["locks"]):
        lock=base/"records.lock"
        assert r.sha(lock)==digest
        paths.add(lock)
        manifest=r.load(lock)
        assert set(manifest)=={str(f.relative_to(base)) for f in base.rglob("*") if f.is_file() and f!=lock}
        for k,h in manifest.items():
            f=base/k
            assert r.sha(f)==h and f.suffix in (".json",".lock",".txt")
            paths.add(f)
        for f in (base/"freeze.json",base/"implementation.json"):
            if f.exists():
                for k,h in r.load(f)["source"].items():
                    src=(HERE/k).resolve()
                    assert r.sha(src)==h
                    paths.add(src)
    helper=audit.u.trial.HELPER
    assert r.sha(helper)==r.load(r.OUT/"freeze.json")["helper"]
    paths.add(helper)
    for f in paths:
        assert f.is_file() and f==f.resolve() and ROOT in f.parents
        assert f.name not in ("owner.json",".owner",".DS_Store")
    return {f.relative_to(ROOT).as_posix():f for f in sorted(paths)}


if __name__=="__main__":
    if not __debug__:
        sys.exit("Verification requires Python assertions")
    entries=files()
    if sys.argv[1:]==["check"]:
        assert (ROOT/"SHA256SUMS").read_bytes()==bundle.inventory(entries)
        assert set(entries)|{"SHA256SUMS"}=={f.relative_to(ROOT).as_posix() for f in ROOT.rglob("*") if f.is_file()}
        print(len(entries),"file hashes and inventory checked")
    else:
        assert len(sys.argv)==3 and sys.argv[1]=="pack"
        bundle.NAME="moltar-semantic/"
        bundle.files=lambda:entries
        bundle.pack(Path(sys.argv[2]))
