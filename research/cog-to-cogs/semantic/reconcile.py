"""Seal the third reader and keep the two corrections to the first audit explicit."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import boundary
import compose
import results

c = results.c
r, p, v, trial, OUT = c.r, c.p, c.v, c.trial, boundary.OUT
SECOND = "ae61fe7213f859bb893c3c1c413a1125b44de40d841eb355efe4fac79b6a5149"
RESERVE = "765e4bb20af6c947054766de795df5dba838a81d34b7850fb14e2b91dc351526"


def corrected(old):
    # The original transcription is immutable. A separate search over
    # all yard units revealed these two shortened scoring phrases.
    events = v.reviewed(old, False)
    docs = list(events)
    for j,phrase in [(27, b"24-yard field by"), (67, b"45-yard goal")]:
        raw = docs[j].encode()
        assert raw.count(phrase)==1
        events[docs[j]] = sorted(events[docs[j]]+[(raw.index(phrase), int(phrase[:2]))])
    return events


def build(lab):
    assert r.sha(OUT/"reserve.json")==RESERVE and r.sha(c.OUT/"records.lock")==SECOND
    old = v.implementation(lab)
    assert all(r.load(c.OUT/"implementation.json")[k]==val for k,val in old.items())
    sources = {k:r.sha(HERE/k) for k in ("boundary.py","BOUNDARY.md","compose.py","checked.mk",
                                         "events.c","verify.h","reconcile.py","test_checked.py")}
    binaries = trial.build(lab)
    for base in ("host/bin","san","android/bin"):
        key = base+"/semantic"
        binaries[key] = r.sha(lab/(key+"3"))
        for name,text in compose.generate():
            assert (lab/base/name).read_text()==text
    return dict(source=sources, build=binaries, reserve=RESERVE, prior=SECOND)


if __name__=="__main__":
    assert __debug__
    lab = Path(sys.argv[1])
    assert r.load(OUT/"reserve.json")==boundary.manifest(lab/"drop_dataset.zip")
    r.save(OUT/"implementation.json", dict(build(lab), utc=trial.utc()))
    print(r.sha(OUT/"implementation.json"))
