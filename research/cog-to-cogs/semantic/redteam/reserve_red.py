"""No questions, answer annotations or predictions in the selection."""
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
CONTEXT=HERE.parent/"context"
sys.path.insert(0,str(CONTEXT))
import measure as m

r=m.r
OUT=m.OUT.parent/"semantic-red"
BASE="0d40832b84d17a848b94d8a1b4215a4128cf7611fdc78e61919d2baca6d7a522"
MARK=re.compile(r"\b(miss\w*|block\w*|wide|short|fail\w*|no good|unsuccessful|denied|void\w*|revers\w*|attempt\w*)\b")


def reserve(path):
    train,dev,ledger,formats=m.w.prior.lock.res.data(path)
    skip={x["passage"] for x in list(train.values())[:300]+list(dev.values())}|set(formats.values())
    seen={x["source"] for x in ledger}
    candidates={}
    for key,row in train.items():
        t=row["passage"]
        if not key.startswith("nfl_") or t in skip or r.digest(t) in seen:
            continue
        s=t.lower()
        n=len(r.mentions(t))
        if not n or n!=s.count("field goal") or re.search(r"\bfgs?\b|yarder|field-goal",s):
            continue
        if any("field goal" in a and MARK.search(a) for a in re.split(r"[.!?\n]",s)):
            candidates[key]=t
    assert len(candidates)==191
    keys=sorted(candidates,key=lambda k:r.digest("context-red\0"+candidates[k]))[:50]
    assert len({candidates[k] for k in keys})==50
    return {k:candidates[k] for k in keys}


def reservation(texts):
    return dict(base=BASE,corpus=r.ZIP,source={k:r.sha(HERE/k) for k in ("PLAN.md","reserve_red.py")},
                articles=[[k,r.digest(t)] for k,t in texts.items()])


if __name__=="__main__":
    assert __debug__ and r.sha(m.OUT/"freeze.json")==BASE
    folder=Path(sys.argv[1])
    old=r.load(m.OUT/"freeze.json")
    assert m.sources()==old["source"]
    for dev in ("host","phone"):
        assert r.sha(folder/dev/"context")==old["binaries"][dev]
    data=reservation(reserve(folder/"drop_dataset.zip"))
    OUT.mkdir()
    r.save(OUT/"reservation.json",data)
    print(len(data["articles"]),r.sha(OUT/"reservation.json"))
