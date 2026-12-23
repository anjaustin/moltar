"""Recount the four presentations from tokens alone, without the target file."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t

LOCK = "e33f9d15cb5a2e053a5035902bc5c291058acc404430bf0be2e880e9889d5c11"
HASHES = {"focus.jsonl":"6af0819a70eb2c0648f9b3602d768f9a602c58d0041fa407df47127319f186fe",
          "focus.tsv":"e946404050359fe37c5c4a49a21a3c9121315df208e6afe55112da8ce24672d7"}


def ledger():
    for name,digest in HASHES.items():
        assert t.sha(HERE/name)==digest
    return list(map(json.loads,(HERE/"focus.jsonl").read_bytes().splitlines()))


def reconstruct(row,pieces):
    reason,mask,text,ids,out,encoded = row
    assert ids[0]==1 and all(k in pieces for k in ids)
    surface = b"".join(pieces[i] for i in ids[1:])
    prefix,q = surface.decode().split("Context:\n")[1].split("\n\nQuestion: ")
    docs = prefix.splitlines()
    question = q.splitlines()[0]
    assert surface==t.prompt(dict(docs=docs,question=question),dict(history_ids=[],passage_ids=range(len(docs))))
    who = re.fullmatch(r"What time does bus ([A-Z]) leave\?",question)[1]
    assert len(docs) in (1,2) and len(ids)==(98 if len(docs)==1 else 113)
    j, = [i for i,d in enumerate(docs) if d.startswith("On ")]
    a,u,b,v = re.fullmatch(r"On today's schedule ([A-Z]) leaves at (\d\d:\d\d) and ([A-Z]) at (\d\d:\d\d)\.",docs[j]).groups()
    assert all(int(z[:2])<24 and int(z[3:])<60 for z in (u,v))
    assert u!=v and a!=b and who in (a,b)
    target = {a:u,b:v}[who]
    assert (reason,mask,text)==("supported",1<<j,f"Bus {who} leaves at {target}.")
    route = {}
    order = 3
    if len(docs)==2:
        x,s,y,d = re.fullmatch(r"Bus ([A-Z]) goes to (\w+), and bus ([A-Z]) goes to (\w+)\.",docs[1-j]).groups()
        route = {x:s,y:d}
        assert set(route)=={a,b} and set(route.values())=={"Knoll","Moss"}
        assert j or y==who
        order = int(x!=who) if j else 2
    answer = t.decode(out,pieces)
    assert answer.encode().hex()==encoded
    match = re.fullmatch(r"(?:Bus )?([A-Z]) (?:leaves|departs) at (\d\d:\d\d)\.",answer)
    if match:
        assert match[1]==who and match[2] in (u,v)
    return (order,who,docs[j],route,who==b,target,bool(match and match[2]==target),not match)


def check(rows):
    pieces = t.vocab("focus.tsv")
    assert len(rows)==404 and len(pieces)==103
    assert set(pieces)=={k for row in rows for k in row[3]+row[4]}
    assert len({tuple(r[3]) for r in rows})==404
    examples = [reconstruct(row,pieces) for row in rows]
    fresh = t.ledger("fresh.jsonl")
    for j,row in enumerate(rows[400:]):
        k = (0,2,12,14)[j]
        assert row[:4]==fresh[k][1:] and row[4:]==fresh[k+1][2:]
    stats = []
    for i,x in enumerate(examples[:400]):
        assert x[0]==i%4
        ref = examples[i-i%4]
        assert x[1:3]==ref[1:3] and x[4:6]==ref[4:6] and (x[0]==3 or x[3]==ref[3])
        y = examples[i^4]
        assert x[1]==y[1] and x[3]==y[3] and x[4]!=y[4] and x[5]!=y[5]
        assert [k for k,(u,v) in enumerate(zip(rows[i][3],rows[i^4][3])) if u!=v]==(
            [71,79] if x[0]<2 else [56,64])
    for j,name in enumerate(("first","second","after","alone")):
        group = examples[j:400:4]
        passed = [x[6] for x in group]
        counts = (sum(passed),sum(a and b for a,b in zip(passed[::2],passed[1::2])))
        stats.append(counts)
        print(name,counts,"ordinal / correct",Counter(x[4:5]+x[6:7] for x in group),
              "vs second",Counter((y[6],x[6]) for x,y in zip(group,examples[1:400:4])))
    print("correct under all four",sum(all(x[6] for x in examples[j:j+4]) for j in range(0,400,4)))
    other = [i for i,x in enumerate(examples[:400]) if x[7]]
    print("outside form",[(i,t.decode(rows[i][4],pieces)) for i in other])
    return stats,other


def raw():
    path = t.RAW/"binding-focus"
    assert t.sha(path/"records.lock")==LOCK
    assert t.load(path/"records.lock")=={str(p.relative_to(path)):t.sha(p) for p in path.rglob("*")
                                        if p.is_file() and p!=path/"records.lock"}
    for device in ("host","phone"):
        assert b"".join((path/f"{device}-{j}.jsonl").read_bytes() for j in range(25))==(HERE/"focus.jsonl").read_bytes()
    assert (path/"host-0.jsonl").read_bytes()==(path/"san-0.jsonl").read_bytes()


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in ([],["raw"])
    if sys.argv[1:]:
        raw()
    check(ledger())
