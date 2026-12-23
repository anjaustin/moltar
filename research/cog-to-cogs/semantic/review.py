"""Independent event transcription, edit construction and source checks."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import holdout as h
import score as s

r,p,OUT = h.r,h.p,h.OUT
RESERVE = "86cc9f9832534dd774949cf79ef4f43dc1962318ec20e6b2c060a77b5bd5feb3"
FIRST = "4ae4f1bba91baa06c7f8693a4bc0a793345ee536897840e9225a1c54ac2ff756"
FIRST_EVENTS = "c742a06b64cd464bb53b63e00c6b8c75b37caf7d81187b647a171c2670a01862"


def verify_prior():
    assert r.sha(r.OUT/"freeze.json")==FIRST and r.sha(r.OUT/"events.lock")==FIRST_EVENTS
    old = r.load(r.OUT/"events.lock")
    assert old["events"]==r.sha(HERE/"events.txt") and old["criteria"]==r.sha(HERE/"EVENTS.md")
    assert r.sha(OUT/"reserve.json")==RESERVE
    assert r.load(r.OUT/"freeze.json")["source"]==s.trial.source()


def implementation(lab):
    verify_prior()
    files = {k:r.sha(HERE/k) for k in ("review.py","holdout.py","REPLICATION.md","reader2.c","revision.mk")}
    bins = s.trial.build(lab)
    for base in ("host/bin","san","android/bin"):
        file = base+"/semantic2"
        bins[file] = r.sha(lab/file)
        assert (lab/base/"store2.c").read_bytes()==(HERE/"store.c").read_bytes().replace(b"0x314d534d",b"0x324d534d")
    return dict(reserve=RESERVE,first=FIRST,events=FIRST_EVENTS,source=files,build=bins)


def reviewed(data,fresh):
    path = HERE/("replication.txt" if fresh else "events.txt")
    rows = path.read_text().splitlines()
    assert len(rows)==len(p.original(data))==(100 if fresh else 86)
    out = {}
    for j,(line,text) in enumerate(zip(rows,p.original(data))):
        idx,*events = line.split()
        assert int(idx)==j
        # Additional explicit offsets allow transcription of shorthand.
        if fresh:
            values = [tuple(map(int,v.split(":"))) for v in events]
        else:
            pos = [m.start() for m in re.finditer(
                rb"\b[0-9]{2}(?=(?:(?:-yard)? (?:and|then) a \d+)?[- ]yard field goal\b|-yarder from )",
                text.encode(),re.I)]
            assert len(pos)==len(events)
            values = list(zip(pos,map(int,events)))
        assert sorted(set(n for n,_ in values))==[n for n,_ in values]
        assert all(0<=i<len(text.encode()) and 0<abs(n)<100 and
                   text.encode()[i:].startswith(str(abs(n)).encode()) for i,n in values)
        out[text] = values
    return out


def direct(qa):
    w = qa["question"].lower().split()
    assert ("longest" in w)!=("shortest" in w)
    return "min" if "shortest" in w else "max"


def replace(text,events,op):
    made = [(pos,n) for pos,n in events if n>0]
    if not made:
        return text,events
    target = (max if op=="max" else min)(n for _,n in made)
    i,n = ([row for row in made if row[1]!=target] or made)[-1]
    val = target+(1 if op=="max" else -1)
    assert 0<val<=99
    raw = text.encode()
    delta = len(str(val))-len(str(n))
    changed = raw[:i]+str(val).encode()+raw[i+len(str(n)):]
    return changed.decode(),[(at+(delta if at>i else 0),val if at==i else v) for at,v in events]


def first_variants(text,events,variant):
    if variant=="original":
        return text,events
    changed = r.change(text,variant=="rotate")
    assert len(text.encode())==len(changed.encode())
    return changed,[(pos,int(changed.encode()[pos:pos+2])*(1 if n>0 else -1)) for pos,n in events]


def value(events,op):
    return p.answers([n for _,n in events])[p.OPS.index(op)]


def correct_inventory(doc,events):
    return not doc["incomplete"] and [(x[4],x[1] if x[0]=="made" else -x[1])
                                      for x in doc["facts"]]==events


def correct_answer(row,doc,events,op):
    if row["decision"]!="supported" or row["op"]!=op:
        return False
    target = value(events,op)
    if target<0 or row["answer"]!=str(target):
        return False
    choices = [(at,n) for at,n in events if n>0]
    if op in ("min","max"):
        choices = [(at,n) for at,n in choices if n==target]
    if op=="first":
        choices = choices[:1]
    if op=="last":
        choices = choices[-1:]
    ((key,revision,indices),) = row["sources"]
    return (doc["id"]==key and doc["revision"]==revision and
            [(doc["facts"][i][4],doc["facts"][i][1]) for i in indices]==choices)


def audit_first(data,archive,drafts):
    refs = reviewed(data,False)
    for group,offset in (("train",0),("dev",100)):
        z = Counter()
        wrong = []
        for j,(key,source,qa) in enumerate(data[group]):
            pair = []
            for side,v in enumerate(("original","shift")):
                i = offset+2*j+side
                row = archive[v][1][group][j]
                doc = archive[v][0][row["subject"]]
                text,events = first_variants(source,refs[source],v)
                op = direct(qa)
                assert doc["source"]==r.digest(text)
                target = str(value(events,op))
                ok = correct_answer(row,doc,events,op)
                model = drafts[i]["answer"]==target
                z["answer"] += ok
                z["draft"] += model
                z["lost"] += model and not ok
                z["inventory"] += correct_inventory(doc,events)
                z["defer"] += row["decision"]=="defer"
                z["unsupported"] += not ok and row["decision"]!="defer"
                z["external_disagrees"] += target not in s.labels(qa,side)[1]
                z["edit_did_not_change_target"] += side and str(value(refs[source],op))==target
                if not ok and row["decision"]!="defer":
                    wrong.append((i,key,row["answer"],target))
                pair.append((ok,model))
            z["pair"] += all(x[0] for x in pair)
            z["draft_pair"] += all(x[1] for x in pair)
        print(group,"source",dict(z),wrong)
    for v in ("original","rotate"):
        z = Counter()
        for i,source in enumerate(refs):
            text,events = first_variants(source,refs[source],v)
            doc = archive[v][0][f"g{i}"]
            assert doc["source"]==r.digest(text)
            z["reports"] += correct_inventory(doc,events)
            for j,op in enumerate(p.OPS):
                row = archive[v][1]["extra"][i*7+j]
                z["supported_correct" if correct_answer(row,doc,events,op) else
                  "defer" if row["decision"]=="defer" else "unsupported"] += 1
        print(v,"source",dict(z))


if __name__=="__main__":
    assert __debug__
    action,folder = sys.argv[1:]
    lab = Path(folder)
    verify_prior()
    if action=="freeze":
        file = OUT/"implementation.json"
        r.save(file,dict(implementation(lab),utc=datetime.now(timezone.utc).isoformat()))
        print(r.sha(file))
    elif action=="first":
        old = p.panels(lab/"drop_dataset.zip")
        memory,model = s.check(old)
        for system in ("host","phone"):
            audit_first(old,memory[system],model[system])
    else:
        raise ValueError(action)
