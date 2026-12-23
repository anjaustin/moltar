"""Keep failed publications out of the separator comparison and account for each."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import collect_red as study

c,s,w,r=study.c,study.score,study.w,study.r
v=s.v
OVERFLOW={"paintFirst-1","quakeFirst-1"}


def original_error(groups,records):
    try:
        s.results(groups,records)
    except KeyError as exc:
        assert exc.args==("read_ns",)
        return f"KeyError: {exc}"
    raise AssertionError("expected the original storage check to stop at the first full journal")


def views(groups,records):
    """Keep both the raw 14,200 responses and a projection onto accepted updates."""
    accepted=[]
    filtered=dict(records)
    timed=dict(records)
    skipped={}
    for g in groups:
        key=w.label(g)
        rec=records[key]
        if key not in OVERFLOW:
            assert all("error" not in a for a in rec["writes"])
            accepted.append(g)
            continue
        assert rec["start"]["entries"]==500 and rec["end"]["entries"]==512
        assert len(rec["writes"])==len(rec["loaded"])==len(g["writes"])==100
        assert len(rec["answers"])==len(g["queries"])==800
        assert [x.get("revision") for x in rec["writes"][:12]]==[2]*12
        assert rec["writes"][12:]==[{"error":"full"}]*88
        previous=records[g["name"]+"-0"]
        assert rec["loaded"][12:]==previous["loaded"][60::5]
        rejected={x["wire"]["id"] for x in g["writes"][12:]}
        assert [q["book"] in rejected for q in g["queries"]]==[False]*96+[True]*704
        counts=Counter()
        for x,raw in zip(g["queries"][96:],rec["answers"][96:]):
            a=v.plain(raw)
            row=int(x["site"]=="Pine")
            op=x["want"]["op"]
            old=c.passed(x["book"],row,op)
            is_review=x["wire"]["op"]=="review"
            want=c.o.expected(op,1,old["basis"],1,prior=old) if is_review else old
            assert a==want and 0<raw["first_ns"]<=raw["complete_ns"]
            assert 0<=raw["native_ns"]<=raw["complete_ns"] and raw["peak_bytes"]>0
            counts[a["status"]]+=1
        skipped[key]=dict(rejected=88,excluded_pairs=44,unchanged=counts)
        accepted.append(dict(g,writes=g["writes"][:12],queries=g["queries"][:96]))
        timed[key]=dict(rec,writes=rec["writes"][:12],loaded=rec["loaded"][:12])
        filtered[key]=dict(timed[key],answers=rec["answers"][:96])
    assert set(skipped)==OVERFLOW
    return accepted,filtered,timed,skipped


def corrected(groups,records):
    message=original_error(groups,records)
    accepted,filtered,_,skipped=views(groups,records)
    results=s.results(accepted,filtered)
    return dict(results,original_error=message,overflow=skipped)
