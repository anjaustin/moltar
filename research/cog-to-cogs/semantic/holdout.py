"""Draw two additional, report-disjoint panels before changing the reader."""
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import panel as p

r = p.r
OUT = r.OUT.parent/"semantic-replication"


def words(text):
    return set(re.findall(r"\w+",text.lower()))


def select(path):
    old = p.panels(path)
    with ZipFile(path) as z:
        train,dev = [json.loads(z.read(f"drop_dataset/drop_dataset_{s}.json")) for s in ("train","dev")]
    blocked = set(p.original(old)) | {x["passage"] for x in dev.values()}
    first = list(train.items())[:300]
    blocked.update(o["passage"] for _,o in first)
    previous = [words(txt) for txt in sorted(blocked)]
    rows = []
    for key,row in train.items():
        text = row["passage"]
        if not key.startswith("nfl_") or text in blocked:
            continue
        vals = r.mentions(text)
        if len({v for _,v in vals})<2 or len(vals)!=text.lower().count("field goal"):
            continue
        qa = [q for q in row["qa_pairs"] if r.Q.fullmatch(q["question"].strip())]
        if qa:
            which = min(qa,key=lambda x:r.digest("question\0"+x["question"]))
            rows.append((r.digest("winner\0"+text),key,text,which))
    picked = []
    for _,key,text,qa in sorted(rows,key=lambda x:x[:2]):
        w = words(text)
        if all(5*len(w&x)<2*len(w|x) for x in previous):
            picked.append((key,text,qa))
            previous.append(w)
        if len(picked)==100:
            break
    assert len(picked)==len({x for _,x,_ in picked})==100
    return dict(train=picked[:50],dev=picked[50:])


def manifest(path):
    data = select(path)
    return dict(dataset=r.ZIP,prior=p.LOCK,
                source={k:r.sha(HERE/k) for k in ("REPLICATION.md","holdout.py","panel.py","reserve.py")},
                cases=[[k,r.digest(text),r.digest(r.encoded(qa))] for g in data.values() for k,text,qa in g])


if __name__=="__main__":
    assert __debug__
    action,path = sys.argv[1:]
    cfg = manifest(Path(path))
    file = OUT/"reserve.json"
    if action=="reserve":
        OUT.mkdir()
        r.save(file,cfg)
    else:
        assert action=="check"
    assert r.load(file)==cfg
    print(r.sha(file),len(cfg["cases"]))
