"""Rebuild in a private directory. No archive, ADB, model or old DB needed."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as v
import measure as m


def replay(groups,san):
    ref=m.r.load(m.HERE/"results.json")
    assert all(ref["phases"][k]==h for k,h in m.w.manifest(groups).items())
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        m.test_context.build(root,san)
        run=m.Run(root)
        records={}
        for g in groups:
            key=m.w.label(g)
            records[key]=run.phase(g)
            assert v.observation(records[key])==ref["observations"][key],key
        assert not (root/"stderr").read_bytes()
        result=v.results(groups,records)
        for group,grades in result["grades"].items():
            assert grades==ref["grades"][group]
        assert result["reviews"]==ref["reviews"]
        if len(groups)==len(ref["phases"]):
            assert m.r.digest(m.r.encoded(result))==ref["evaluation"]
        print(len(groups),"restarts,",sum(len(g["writes"]) for g in groups),"entries,",
              sum(len(g["queries"]) for g in groups),"responses and citations matched")


if __name__=="__main__":
    if not __debug__ or len(sys.argv) not in (2,3) or sys.argv[2:] not in ([],["--san"]):
        sys.exit("usage: python3 -IB replay_context.py DROP.zip [--san]")
    replay(m.w.phases(Path(sys.argv[1])),bool(sys.argv[2:]))
