"""Verify the two locks, visit, grades and cross-build agreement; export results."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnostics as d
sys.path.insert(0,str(d.c.z.CONTEXT))
import summary as previous

a=d.a
study=a.study
HERE,OUT,w,r=study.HERE,study.OUT,a.w,a.r
FREEZE="25dc21183d5e412461ca69706b94a07054f262b2998a6f89a235fb2c6a12814d"
SEAL="ff02d017ad8943d4c0089b9851c7b52cf4d61a61980aabbacd526e74384364ce"


def locked():
    assert r.sha(OUT/"records.lock")==SEAL and study.inventory()==r.load(OUT/"records.lock")
    assert r.sha(OUT/"freeze.json")==FREEZE
    frozen=r.load(OUT/"freeze.json")
    assert frozen["red"]==study.sources()
    return frozen


def receipt(groups,frozen):
    old=previous.OUT,previous.FREEZE
    previous.OUT,previous.FREEZE=OUT,FREEZE
    try:
        return previous.receipt(groups,frozen)
    finally:
        previous.OUT,previous.FREEZE=old


def summarize(path):
    frozen=locked()
    groups=a.c.phases(path)
    study.verify(groups,frozen)
    results=dict(freeze=FREEZE,seal=SEAL,phases=frozen["phases"],binaries=frozen["binaries"],
                 health=receipt(groups,frozen),timing={})
    for dev in study.m.DEVICES:
        records={w.label(g):r.load(OUT/dev/(w.label(g)+".json")) for g in groups}
        hashes={k:a.v.observation(rec) for k,rec in records.items()}
        raw=d.account(groups,records)
        report=a.corrected(groups,records)
        digest=r.digest(r.encoded(report))
        assert results.setdefault("observations",hashes)==hashes
        assert results.setdefault("evaluation",digest)==digest
        assert results.setdefault("raw",raw)==raw
        if dev=="host":
            results["distinctions"]=d.distinctions(groups,records)
            results["flagged"]=Counter(key+"/"+issue for key,_,issue,*_ in report.pop("faults"))
            results.update(report)
            examples=list(d.examples(groups,records))
        if dev!="san":
            # Timings cover every answer and only successful publications.
            timed=a.views(groups,records)[2]
            times=previous.timing(groups,timed)
            assert times["queries"]["all"]["n"]==raw["queries"]
            assert sum(x["n"] for x in times["writes"].values())==raw["accepted_writes"]
            results["timing"][dev]=times
    return results,examples


if __name__=="__main__":
    assert __debug__
    action,path=sys.argv[1:]
    result,examples=summarize(Path(path))
    for name,data in (("results.json",(json.dumps(result,sort_keys=True,indent=2)+"\n").encode()),
                      ("examples.jsonl",b"".join(map(r.encoded,examples)))):
        if action=="export":
            with (HERE/name).open("xb") as f:
                f.write(data)
        else:
            assert action=="check"
        assert (HERE/name).read_bytes()==data
        print(name,r.digest(data))
    print(result["raw"],result["health"])
    print("Preserved:",result["original_error"],result["overflow"])
    print("Phone reviews:",result["timing"]["phone"]["queries"]["review"])
