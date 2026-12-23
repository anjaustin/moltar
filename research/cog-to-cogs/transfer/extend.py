"""Unselected bAbI tasks and tests of the story conventions.

RAW: six tasks scored exactly on the standalone host reader. NODES:
change the domain, replace all identifiers, change the question subject,
and challenge the event order. REFLECT: the generator of these stories
can make position or vocabulary a shortcut. SYNTHESIZE: score the other
14 test files, all 6,000 renamed cases and the enumerated movement
trajectories. Preserve deferrals. Never infer correctness from a hit on
the right word in a longer answer. No tuning on the additional split.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools as it
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import reserve
import prose

EXTRA = tuple(i for i in range(1,21) if i not in reserve.TASKS)
SUBS = dict(zip(("Mary","John","Daniel","Sandra","milk","apple","football",*reserve.ROOMS),
                ("Moira","Eli","Ravi","Anna","basket","pear","pencil","beach","market","lab","loft","inn","farm")))


def rename(s):
    return re.sub(r"\b\w+\b",lambda m:SUBS.get(m[0],m[0]),s)


def movements():
    for first,second in it.permutations(("Nan","Hal","Ada"),2):
        for start,meet,end in it.product(("park","cafe","pier"),repeat=3):
            for drop in (True,False):
                p = (f"{first} went to the {start}. {first} got the basket there. "
                     f"{first} and {second} journeyed to the {meet}. ")
                if drop:
                    p += f"{first} dropped the basket. "
                p += f"{first} moved to the {end}."
                yield f"Where is {first}?",p,end
                yield f"Where is {second}?",p,meet
                yield "Where is the basket?",p,meet if drop else end
                for place in ("park","cafe","pier"):
                    yield f"Is {second} in the {place}?",p,"yes" if place==meet else "no"


def cases(path):
    orig = reserve.TASKS
    try:
        reserve.TASKS = tuple(range(1,21))
        data = sorted(reserve.stories(path),key=lambda x:(x["task"],x["line"]))
    finally:
        reserve.TASKS = orig
    assert Counter(x["task"] for x in data) == {t:1000 for t in range(1,21)}
    for x in data:
        q,p,a = [x[k] for k in ("question","story","target")]
        if x["task"] in EXTRA:
            yield str(x["task"]),q,p,a
        else:
            assert rename(p)!=p
            yield "renamed",rename(q),rename(p),rename(a)
    for q,p,a in movements():
        yield "events",q,p,a


def score(rows,predictions):
    totals = {}
    lines = predictions.decode().splitlines()
    assert len(rows)==len(lines)
    for (task,q,p,answer),line in zip(rows,lines):
        reason,mask,text = line.split("\t")
        if reason=="supported":
            assert mask=="1"
            outcome = "exact" if text==answer else "wrong"
        else:
            outcome = reason
        totals.setdefault(task,Counter())[outcome] += 1
    for task,count in totals.items():
        print(task,dict(count))
    return totals


if __name__ == "__main__":
    assert __debug__
    action,directory,dataset,*args = sys.argv[1:]
    raw,source = Path(directory),Path(dataset)
    freeze = raw.parent/"transfer/freeze.json"
    assert prose.digest(freeze)==prose.TRIAL
    rows = list(cases(source))
    payload = b"".join(prose.inputs(rows))
    meta = dict(code=prose.digest(Path(__file__)),loader=prose.digest(HERE/"reserve.py"),
                serializer=prose.digest(HERE/"prose.py"),dataset=reserve.SHA,rows=len(rows),
                payload=hashlib.sha256(payload).hexdigest(),reader=prose.load(freeze)["build"]["bin/stories"])
    if action=="run":
        reader = Path(args[0])
        assert prose.digest(reader)==meta["reader"]
        raw.mkdir()
        prose.save(raw/"freeze.json",dict(meta,utc=datetime.now(timezone.utc).isoformat()))
        with (raw/"output.tsv").open("xb") as f:
            sp.run([reader],input=payload,stdout=f,check=True)
        prose.save(raw/"records.lock",{p.name:prose.digest(p) for p in raw.iterdir()})
    else:
        assert action=="check"
    frozen = prose.load(raw/"freeze.json")
    assert frozen==dict(meta,utc=frozen["utc"])
    assert prose.load(raw/"records.lock")=={p.name:prose.digest(p) for p in raw.iterdir() if p.name!="records.lock"}
    score(rows,(raw/"output.tsv").read_bytes())
    print(prose.digest(raw/"records.lock"))
