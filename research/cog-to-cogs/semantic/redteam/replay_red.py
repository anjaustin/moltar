"""Replay the original collection, including its over-capacity writes, offline."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
import reconcile_red as a


def replay(path,san):
    ref=a.r.load(a.study.HERE/"results.json")
    groups=a.c.phases(path)
    assert ref["phases"]==a.w.manifest(groups)
    with TemporaryDirectory() as folder:
        lab=Path(folder)
        a.study.m.test_context.build(lab,san)
        machine=a.study.m.Run(lab)
        records={}
        for g in groups:
            key=a.w.label(g)
            rec=machine.phase(g)
            assert a.v.observation(rec)==ref["observations"][key],key
            records[key]=rec
        assert not (lab/"stderr").read_bytes()
        result=a.corrected(groups,records)
        assert a.r.digest(a.r.encoded(result))==ref["evaluation"]
        print(len(groups),"restarts,",sum(len(x["answers"]) for x in records.values()),
              "answers and citations matched, including original failures")


if __name__=="__main__":
    if not __debug__ or len(sys.argv) not in (2,3) or sys.argv[2:] not in ([],["--san"]):
        sys.exit("usage: python3 -IB replay_red.py DROP.zip [--san]")
    replay(Path(sys.argv[1]),bool(sys.argv[2:]))
