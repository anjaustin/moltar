"""Commands for the store, structured calculation and frozen-model arms."""
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import reserve as r
import test_semantic as t

LOCK = "5c8bdf48f7aa08165de2d5f8633d0c888c8156a90d729d8abb37777c5aecd34b"
QUESTIONS = [t.LONG.replace("longest", w) for w in ("shortest", "longest", "first", "last")] + [
    "How many field goals were made?", "How many total yards of field goals were made in the game?",
    "How many yards longer was the longest field goal than the shortest?"]
OPS = ["min","max","first","last","count","sum","range"]
UNKNOWN = "The records do not establish that amount."
CONFLICT = "The recorded amounts conflict."
DEFER = "I need more information."


def panels(path):
    assert r.sha(r.OUT/"reserve.json") == LOCK
    assert r.load(r.OUT/"reserve.json") == r.manifest(path)
    return r.select(path)[0]


def original(data):
    return dict.fromkeys(p for group in ("train","dev") for _,p,_ in data[group])


def model(data):
    for group in ("train","dev"):
        for _,p,qa in data[group]:
            for text in (p,r.change(p)):
                yield dict(passage=text,question=qa["question"])


def inputs(data):
    for n in range(1,7):
        yield from product((-44,-17,17,36,44),repeat=n)
    for p in original(data):
        for text in (p,r.change(p),r.change(p,True)):
            yield tuple(x for _,x in r.mentions(text))


def signed(data):
    return "".join(" ".join(map(str,(len(xs),*xs)))+"\n" for xs in inputs(data)).encode()


def answers(xs):
    vals = [x for x in xs if x > 0]
    if not vals:
        return [-1,-1,-1,-1,0,-1,-1]
    a,b = min(vals),max(vals)
    return [a,b,vals[0],vals[-1],len(vals),sum(vals),b-a]


def phases(data):
    ps = original(data)
    all_docs = {**ps,**dict.fromkeys(p for _,p,_ in data["wide"])}
    ids = {p:f"g{i}" for i,p in enumerate(all_docs)}
    assert len(ps)==86 and len(all_docs)==192
    for base,name in enumerate(("original","shift","rotate")):
        def edited(p):
            return r.change(p,base==2) if base else p
        docs = ps if base else all_docs
        puts = [t.put(edited(p),ids[p],base,"game") for p in docs]
        requests = {}
        if base < 2:
            for group in ("train","dev"):
                requests[group] = [t.ask(qa["question"],ids[p]) for _,p,qa in data[group]]
        if not base:
            requests["wide"] = [t.ask(qa["question"],ids[p]) for _,p,qa in data["wide"]]
        if base != 1:
            requests["extra"] = [t.ask(q,ids[p]) for p in ps for q in QUESTIONS]
        yield name,puts,requests


def fees():
    other = t.put("The monthly fee at Mesa is $11.", "user")
    current = "The monthly fee at Loom is $23."
    edits = [[t.put(t.LOOM,"doc"),other],
             [t.put(current,"receipt")],
             [t.put(current.replace("23","31"),"receipt",1),
              t.put(current,"user",1)],
             [t.put("The monthly fee at Loom is $23 if approved.","receipt",2)],
             [t.put(current,"receipt",3)]]
    questions = [t.ask(q) for q in (t.Q,"What was the old monthly fee at Loom?",
                 "What unapproved monthly fee was proposed at Loom?", t.Q.replace("Loom","Mesa"),
                 t.Q.replace("Loom","Looms"),"What will the monthly fee at Loom be tomorrow?")]
    expected = [[UNKNOWN,"$19","$26","$11",DEFER,DEFER],
                ["$23","$19","$26","$11",DEFER,DEFER],
                [CONFLICT,"$19","$26",DEFER,DEFER,DEFER],
                [DEFER]*6,["$23","$19","$26",DEFER,DEFER,DEFER]]
    for i,puts in enumerate(edits):
        yield str(i), puts, questions, expected[i]


def sessions(data):
    for name,puts,queries in phases(data):
        yield name,puts,queries
    for name,puts,questions,_ in fees():
        yield "fee"+name,puts,{"fee":questions}
