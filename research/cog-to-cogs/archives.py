"""Seal the two local evidence packages; never follow links into a laboratory."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT/"build/cog-to-cogs"
OLD = RAW/"transfer-source"
sys.path.insert(0,str(HERE/"verification"))
import bundle as writer


def load(p):
    return json.loads(p.read_bytes())


def checked(path,h):
    assert path.is_file() and not path.is_symlink(),path
    assert sha256(path.read_bytes()).hexdigest()==h,path
    return path


def sealed(locks):
    paths = set()
    for name,h in locks.items():
        folder = RAW/name
        lock = checked(folder/"records.lock",h)
        paths.add(lock)
        entries = load(lock)
        assert set(entries)=={str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() and p!=lock}
        for key,digest in entries.items():
            paths.add(checked(folder/key,digest))
    return paths


def sources(name):
    return {p for p in (HERE/name).iterdir() if p.suffix in (".py",".tsv",".md",".jsonl",".c")}


def transfer():
    sys.path.insert(0,str(HERE/"transfer"))
    import controls
    import year_audit
    paths = sealed(controls.LOCKS) | sources("transfer")
    paths.update(sealed({"years":year_audit.LOCK}))
    year_audit.verify()
    paths.add(checked(HERE/"transfer/consistency.jsonl","e87f5a3596500dca79ca6f08255820962b91b009ba648ec9e1ea0ce3895cb32b"))
    paths.update(sealed({"quotes":"361e6e93132713fe4b575a890f23b8e12cb10be9ac49a760bf8e54a59e504290"}))
    for key,h in load(RAW/"quotes/freeze.json")["source"].items():
        paths.add(checked((HERE/"transfer"/key).resolve(),h))
    paths.add(checked(RAW/"binding-fresh/freeze.json","04b8a7a682999bf0cc50e53f5f469ba8979c0de1c50bf2140067f73d080e59bd"))
    prior = RAW/"transfer-prior"
    meta = checked(prior/"freeze.json","2047957b7419d363ab0daf19b37e274a2a5bf03e1622997813850bb317a17501")
    paths.add(meta)
    paths.update(checked(prior/key,h) for key,h in load(meta)["source"].items())
    for name,base in (("transfer",OLD),("transfer-final",ROOT)):
        for key,h in load(RAW/name/"freeze.json")["source"].items():
            paths.add(checked(base/key,h))
    controls.checks()
    check = RAW/"transfer-checks/SHA256SUMS"
    paths.add(check)
    for line in check.read_text().splitlines():
        h,name = line.split("  ")
        paths.add(checked((check.parent/name).resolve(),h))
    paths.update(HERE/k for k in ("coverage/partial.c","coverage/inventory.c","verification/boundaries.c",
                 "verification/regression.py","relations/turns.jsonl","relations/transfer.jsonl",
                 "challenge/cases.jsonl","challenge/labels.jsonl","remedy.jsonl","june/june.jsonl","july/july.jsonl"))
    paths.update(ROOT/k for k in ("research/memory/test_chat.py","research/check.sh","research/check-model.sh",
                                  "research/checkpoints.sh","research/colbert/test_index.py","research/colbert/test_retrieval.py"))
    return paths


def binding():
    sys.path.insert(0,str(HERE/"binding"))
    import replay
    paths = sealed(replay.LOCKS) | sources("binding")
    paths.add(checked(HERE/"transfer/final.tsv","20c80dffc170d7eb67cd70b3a75e0fd0eca039837c847e2ebf1433be3e6e76c2"))
    paths.add(checked(RAW/"challenge/cases.jsonl","a0d41a420cf02621d080cb4605986b4a1957f994d4ef0e49667e44d6e977d84d"))
    for x in load(RAW/"binding/freeze.json")["rows"]:
        paths.add(checked(RAW/"challenge/host"/x["source"],x["sha"]))
    paths.add(checked(RAW/"transfer/freeze.json","de4ca1f3537d6ef6c9f6c813f7caf59668c2bd856c095260261f0839678e0d5f"))
    for name in replay.LOCKS:
        for key,h in load(RAW/name/"freeze.json")["source"].items():
            base = OLD if name=="binding-fresh" else ROOT
            path = (base/"research/cog-to-cogs/binding"/key).resolve()
            paths.add(checked(path,h))
    paths.add(ROOT/"research/memory/bench_http.py")
    paths.add(HERE/"verification/panel.py")
    paths.update(OLD/k for k in ("research/memory/bench_http.py","research/cog-to-cogs/verification/panel.py"))
    return paths


def files(name):
    paths = transfer() if name=="transfer" else binding()
    paths.update(HERE/k for k in ("archives.py","FINDINGS.md","README.md","REPRODUCE.md"))
    paths.update(HERE/"verification"/k for k in ("audit.py","bundle.py","pieces.py","pieces.c"))
    paths.update(ROOT/k for k in ("README.md","ARCHITECTURE.md","PRD.md","PERFORMANCE.md","COG_TO_COGS.md"))
    paths.add(checked(RAW/"natural/device.py","5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"))
    for p in paths:
        assert p.is_file() and p==p.resolve() and ROOT in p.parents,p
        assert p.name not in ("owner.json",".owner",".DS_Store") and p.suffix not in (".gguf",".so",".dylib")
    return {str(p.relative_to(ROOT)):p for p in sorted(paths)}


if __name__=="__main__":
    assert __debug__
    name,action,*args = sys.argv[1:]
    assert name in ("transfer","binding")
    entries = files(name)
    if action=="check":
        assert not args and (ROOT/"SHA256SUMS").read_bytes()==writer.inventory(entries)
        assert set(entries)|{"SHA256SUMS"}=={str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()}
        print(name,len(entries),"file hashes and inventory checked")
    else:
        assert action=="pack" and len(args)==1
        writer.NAME = "moltar-"+name+"/"
        writer.files = lambda:entries
        writer.pack(Path(args[0]))
