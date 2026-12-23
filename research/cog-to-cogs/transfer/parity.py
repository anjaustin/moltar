"""Compare earlier positive panels, ranker output and default delivery.

Require release CLI parity on the 200 in-scope earlier requests and the
16 count regressions. The 32 challenges have new expectations in trial.py.
Compare the prior five hits and complete new wider snapshot prefix. Collect
unflagged server results independently and compare with the frozen reference
in the main trial. Never select, retry or merge differing observations.
"""
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import trial as t

r = t.r
DATA = t.ROOT/"transfer"
OUT = t.ROOT/"transfer-parity"
OLD = {"verification":100,"coverage":100,"coverage-limits":16}


def inputs(lab):
    plan = r.load(DATA/"freeze.json")
    assert r.sha(DATA/"freeze.json") == "de4ca1f3537d6ef6c9f6c813f7caf59668c2bd856c095260261f0839678e0d5f"
    assert all(plan["build"][k] == h for k,h in r.identity(lab).items())
    assert plan["source"] == t.sources()
    expected = {}
    for panel,n in OLD.items():
        previous = t.ROOT/panel
        assert r.load(previous/"indexes.json")["files"] == r.index_files(previous)
        for i in range(n):
            row = r.load(previous/f"host/{i}-stream.json")
            expected[f"{panel}-{i}"] = dict(text=row["reply"]["response"], check=row["reply"]["verification"],
                                           snapshot=row["snapshot"])
    return dict(utc=r.now(),trial=r.sha(DATA/"freeze.json"),indexes=r.sha(DATA/"indexes.json"),
                prior=r.sha(lab/"original/bin/moltar_rag_native"),source=r.sha(Path(__file__)),
                manifests={k:r.sha(t.ROOT/k/"indexes.json") for k in OLD},expected=expected)


def collect(lab):
    meta = inputs(lab)
    OUT.mkdir()
    r.save(OUT/"freeze.json",meta)
    env = r.environment(lab)
    work = lab/"positive"
    work.mkdir()
    for panel,n in OLD.items():
        previous = t.ROOT/panel
        cwd = work/panel
        shutil.copytree(previous/"inputs",cwd/"inputs")
        for c in r.load(previous/"freeze.json")["panel"][:n]:
            name = f"{panel}-{c['i']}"
            if c["history"]:
                shutil.copyfile(cwd/f"inputs/{c['i']}/seed",cwd/(name+".v3"))
            args = r.options(c,"cli",name)
            if panel=="coverage" and c["i"]<32:
                args[:4] = ["-t","3","-c","2048"]
            proc = r.sp.run([lab/"bin/moltar-agent",lab/r.GEN,*args,"--prompt",c["question"]],
                            env=env,cwd=cwd,capture_output=True,timeout=240,check=True)
            check = json.loads(proc.stderr.split(b"[moltar] verification=")[1].splitlines()[0])
            assert proc.stdout.endswith(b"\n")
            r.save(OUT/(name+".json"),dict(text=proc.stdout[:-1].decode(),check=check,
                                           snapshot=(cwd/(name+".v3")).read_bytes().hex()))
        assert r.index_files(cwd) == r.load(previous/"indexes.json")["files"]
    assert r.index_files(DATA) == r.load(DATA/"indexes.json")["files"]
    query = work/"question"
    for c in r.load(DATA/"freeze.json")["panel"]:
        if not c["docs"]:
            continue
        query.write_text(c["question"])
        idx = DATA/f"inputs/{c['i']}/index"
        for base,k in (("original/bin",5),("bin",16)):
            result = r.sp.run([lab/base/"moltar_rag_native","query",query,idx,"native",lab/r.ENC,str(k),"--snapshot"],
                              env=env,capture_output=True,timeout=180,check=True)
            with (OUT/f"{c['i']}-{k}.txt").open("xb") as f:
                f.write(result.stdout)
    r.arms, r.source, r.panel = lambda i,mobile:["off"],t.sources,t.panel
    r.PROGRAMS = [*r.PROGRAMS,"stories"]
    shutil.copytree(DATA/"inputs",work/"inputs")
    for name in ("freeze.json","indexes.json"):
        shutil.copy2(DATA/name,work/name)
    r.host(lab,work)
    shutil.move(work/"host",OUT/"host")
    r.save(OUT/"records.lock",t.hashes(OUT))


def check(compare):
    assert t.hashes(OUT) == r.load(OUT/"records.lock")
    meta = r.load(OUT/"freeze.json")
    assert meta["source"] == r.sha(Path(__file__)) and meta["trial"] == r.sha(DATA/"freeze.json")
    assert meta["indexes"] == r.sha(DATA/"indexes.json")
    assert set(meta["expected"]) == {f"{k}-{i}" for k,n in OLD.items() for i in range(n)}
    differences = [name for name,expected in meta["expected"].items() if r.load(OUT/(name+".json")) != expected]
    print("prior CLI matches",216-len(differences),differences)
    hits = checked = 0
    errors = []
    for c in r.load(DATA/"freeze.json")["panel"]:
        i,n = c["i"], len(c["docs"])
        row = r.load(OUT/f"host/{i}-off.json")
        if n:
            old,new = [(OUT/f"{i}-{k}.txt").read_text().splitlines() for k in (5,16)]
            assert len(old)==1+2*min(n,5) and len(new)==1+2*min(n,16)
            assert old == new[:len(old)] and old[0] == f"MOLTAR1|{n}"
            ids = []
            for j in range(min(n,16)):
                rank,value,doc,size = map(int,new[2*j+1].split("|"))
                text = new[2*j+2]
                assert text == c["docs"][doc] and size == len(text.encode()) and rank == j+1
                ids.append((doc,value))
            assert len(set(doc for doc,v in ids)) == len(ids) and ids == sorted(ids,key=lambda p:(-p[1],p[0]))
            assert row["reply"]["passage_ids"] == [doc for doc,v in ids[:5]]
            hits += min(n,5)
            checked += len(ids)
        assert "verification" not in row["reply"]
        if compare:
            ref = r.load(DATA/f"host/{i}-old.json")
            if any(ref[k]!=row[k] for k in ("reply","snapshot")):
                errors.append(i)
    print("ranked entries",hits,checked,"default differences",errors if compare else "pending")
    assert not errors and not differences


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) <= 2
    if len(sys.argv)==2:
        collect(Path(sys.argv[1]).resolve())
    check(len(sys.argv)==1)
