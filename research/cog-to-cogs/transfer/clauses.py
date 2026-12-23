"""Test two generalizations of the exposed sentence experiment, outside chat.

RAW: frames.py returned seven spans including a surname in place of a
full name. NODES: separate name resolution, horizontal phrase boundaries
and changes in polarity. REFLECT: measure a unique preceding full name
and, separately, allow a leading clause or a phrase ending at a comma.
Try passive agency and the missing location, time, number or subject
with all overt predicate words intact. Conflicting candidate spans veto.
SYNTHESIZE: evaluate both methods on the exposed SQuAD 2.0 development
set and then all of its previously unused training split. No fitting.
Keep the two splits separate. Count unique paragraph/question pairs and
overlap. Require exact span equality to at least one reference; report
standard normalized exact matches separately. Preserve every failure,
including approvals of unanswerable questions. No use of these guesses
as facts in chat, even on a correct match.
"""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import string
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import frames
import prose

TRAIN = "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"
URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"
OUT = HERE.parents[2]/"build/cog-to-cogs/clauses"
ENDS = r"(?=[.!?](?: |$))"
START = r"(?:\A|(?<=[.!?]) )"
PERSON = r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"


def normalized(s):
    text = s.lower().translate(str.maketrans("","",string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",text).split())


def whole_name(q,p,start,end):
    surname = p[start:end]
    if q.startswith("Who ") and re.fullmatch(PERSON,surname):
        matches = {}
        for m in re.finditer(rf"\b{PERSON} {re.escape(surname)}\b",p[:start]):
            if m[0].split()[0] not in {"The","In","By","With","When","For","As","After","Before","At","To","Of"}:
                matches[m[0]] = m.span()
        if len(matches)>1:
            return None
        if matches:
            return next(iter(matches.values()))
    return start,end


def passive(q):
    parts = q.rstrip("?").split()
    if len(parts)<4 or parts[0]!="Who" or parts[1] not in ("was","were","is","are"):
        return
    if parts[-1]=="by":
        parts.pop()
    for k in range(3,len(parts)):
        predicate = " ".join(parts[2:k]+parts[1:2]+parts[k:]+["by"])
        yield "agent",rf"(?i:{re.escape(predicate)}) ({frames.NAME})"


def candidates(q,p):
    narrow,broad = {},{}
    if not q.endswith("?") or frames.STOP.search(q):
        return narrow,broad
    # Two passes share the exact same underlying text. Never infer
    # the missing subject from a title or the previous QA turn.
    for kind,body in [*frames.patterns(q),*passive(q)]:
        for m in re.finditer(START+body+r"(?=[.,;!?](?: |$))",p):
            if frames.STOP.search(m[0]):
                continue
            sp = whole_name(q,p,*m.span(1))
            if sp is None:
                return {},{}
            start,end = sp
            proposal = (kind,start,end)
            answer = p[start:end]
            broad[answer] = proposal
            if kind!="agent" and re.match(ENDS,p[m.end():]):
                narrow[answer] = proposal
    return narrow,broad


def predict(data):
    for i,q,p,_ in data:
        strict,wide = candidates(q,p)
        if len(strict)==1 or len(wide)==1:
            yield [i,*[list(next(iter(x.values()))) if len(x)==1 else [] for x in (strict,wide)]]


def score(data,obs):
    counts = Counter()
    results = {i:(a,b) for i,a,b in obs}
    assert len(results)==len(obs)
    for i,q,p,labels in data:
        counts["answerable" if labels else "impossible"]+=1
        for arm,proposal in enumerate(results.pop(i,([],[]))):
            if not proposal:
                continue
            kind,lo,hi = proposal
            assert 0<=lo<hi<=len(p)
            span = p[lo:hi]
            label = "impossible" if not labels else "exact" if span in labels else "miss"
            counts[arm,label]+=1
            if labels and normalized(span) in {normalized(x) for x in labels}:
                counts[arm,"normalized"]+=1
    assert not results
    return counts


def main(mode,dev,train):
    assert prose.digest(dev)==prose.DATA and prose.digest(train)==TRAIN
    files = {k:prose.digest(HERE/k) for k in ("frames.py","prose.py","clauses.py")}
    meta = dict(sources=files,dev=prose.DATA,train=TRAIN,counts=[11873,130319])
    if mode=="run":
        OUT.mkdir()
        prose.save(OUT/"freeze.json",dict(meta,utc=datetime.now(timezone.utc).isoformat()))
    else:
        assert mode=="check"
        assert prose.load(OUT/"records.lock")=={p.name:prose.digest(p) for p in OUT.iterdir() if p.name!="records.lock"}
    freeze = prose.load(OUT/"freeze.json")
    assert freeze==dict(meta,utc=freeze["utc"])
    previous = set()
    for j,path in enumerate((dev,train)):
        data = list(prose.cases(prose.load(path)))
        assert len(data)==len({x[0] for x in data})==meta["counts"][j]
        keys = {(q,p) for i,q,p,a in data}
        obs = list(predict(data))
        record = OUT/f"{j}.json"
        if mode=="run":
            prose.save(record,obs)
        assert obs==prose.load(record)
        print(path.name,len(keys),"unique",len(keys&previous),"overlap",score(data,obs),flush=True)
        previous = keys
    if mode=="run":
        prose.save(OUT/"records.lock",{p.name:prose.digest(p) for p in OUT.iterdir()})
    print(prose.digest(OUT/"records.lock"))


if __name__=="__main__":
    assert __debug__
    main(sys.argv[1],*(Path(s) for s in sys.argv[2:]))
