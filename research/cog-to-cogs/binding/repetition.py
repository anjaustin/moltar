"""Factor the two repeated names in the route record. Reuse the order binaries."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import focus
import order

f,s,r,t = focus.f,focus.s,focus.r,order.t
OUT = t.RAW/"binding-repetition"
NAMES = ("GJ","LN","RT","UY","XZ")
TIMES = (("04:26","13:26"),("19:43","08:43"),("16:51","20:51"),
         ("23:33","03:33"),("10:17","21:17"),("15:16","15:41"),
         ("06:48","06:34"),("20:23","20:39"),("17:55","17:04"),("08:31","08:44"))
ORDERS = ("AB","BA","AX","XA","YB","BY","YX","XY","alone")
VOCAB = "a2e7aafa3d7577eb5467f45391b01dd52995aa3065ebe7e574d4f82de86abf26"


def plan():
    path = focus.OUT
    assert t.sha(path/"records.lock")==order.LOCK
    assert all(t.sha(path/k)==v for k,v in t.load(path/"records.lock").items())
    prior = t.load(path/"freeze.json")
    source = prior["source"].copy()
    assert all(t.sha(HERE/k)==v for k,v in source.items())
    source.update({k:t.sha(HERE/k) for k in ("REPETITION.md","repetition.py","clock_trace.py","order.py","focus.jsonl")})
    old = set("KM"+"".join(f.LETTERS+focus.PAIRS))
    assert not old.intersection("".join(NAMES)+"EO")
    assert not set(TIMES).intersection(f.TIMES+focus.TIMES)
    examples = []
    for i,names in enumerate(NAMES):
        for j,times in enumerate(TIMES):
            a = (i+j)%2
            labels = dict(A=names[a],B=names[1-a],X="EO"[a],Y="OE"[a])
            assert len(set(labels.values()))==4
            for k in (0,1):
                schedule = f"On today's schedule {names[k]} leaves at {times[0]} and {names[1-k]} at {times[1]}."
                for mode in ORDERS:
                    docs = [schedule]
                    if mode!="alone":
                        docs.insert(0,f"Bus {labels[mode[0]]} goes to Knoll, and bus {labels[mode[1]]} goes to Moss.")
                    examples.append(dict(bus=names[a],times=list(times),slot=k^a,mode=mode,docs=docs,
                                         question=f"What time does bus {names[a]} leave?",target=times[k^a]))
    assert len(examples)==len({(x["question"],*x["docs"]) for x in examples})==900
    return dict(source=source,parent=order.LOCK,helper=r.HELPER_SHA,build=prior["build"],
                vocab=VOCAB,examples=examples+prior["examples"][:2])


def inputs(j,examples):
    batch = examples[18*j:18*j+18]
    if not j:
        batch += examples[900:]
    return str(len(batch))+"\n"+"".join(
        "\n".join([x["question"],*x["docs"],*([""] if len(x["docs"])==1 else [])])+"\n" for x in batch)


def records(device):
    rows = []
    for j in range(50):
        batch = list(map(json.loads,(OUT/f"{device}-{j}.jsonl").read_bytes().splitlines()))
        if not j:
            assert batch[-2:]==order.ledger()[:2]
            batch = batch[:-2]
        assert len(batch)==18
        rows.extend(batch)
    return rows


def store_pieces(lab,rows):
    assert t.sha(lab/"pieces")==t.load(t.RAW/"binding-fresh/freeze.json")["build"]["pieces"]
    table = sp.run([lab/"pieces",lab/s.GEN],input=" ".join(map(str,range(65536))).encode(),
                   capture_output=True,check=True).stdout
    assert t.sha256(table).hexdigest()==VOCAB
    tokens = sorted({k for row in rows for k in row[3]+row[4]})
    lines = table.splitlines(keepends=True)
    with (OUT/"pieces.txt").open("xb") as dst:
        for i in tokens:
            dst.write(lines[i])


def score(meta):
    states = set()
    for visit in OUT.glob("visit-*"):
        setup,finish = [t.load(visit/k) for k in ("setup.json","cleanup.json")]
        assert setup["freeze"]==t.sha(OUT/"freeze.json")
        assert setup["staged"]==finish["removed"]=={k:meta["build"][k if k==s.GEN else "android/bin/"+k]
                                                      for k in (s.GEN,"fresh",*r.LIBS)}
        assert finish["absent"] and finish["before"]["identity"]==["2000","devonn","34"]
        assert finish["before"]["names"]=="4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
        assert not finish["before"]["links"]
        assert all(finish["before"][k]==finish["after"][k] for k in ("identity","names","links","config"))
        for path in visit.glob("[0-9]*.json"):
            row = t.load(path)
            j = int(path.stem)
            assert j not in states and row["record"]==t.sha(OUT/f"phone-{j}.jsonl")
            assert row["state"]["BatteryLevelLow"]=="false" and row["state"]["Thermal Status"]=="0"
            states.add(j)
    assert states==set(range(50))
    assert (OUT/"san-0.jsonl").read_bytes()==(OUT/"host-0.jsonl").read_bytes()
    table = {int(i):bytes.fromhex(x) for i,e,x in (s.split(" ") for s in (OUT/"pieces.txt").read_text().splitlines())
             if int(e)==(int(i)==7)}
    hosts,phones = records("host"),records("phone")
    assert set(table)=={k for row in hosts+phones for k in row[3]+row[4]}
    print("pieces",len(table),"different records",[i for i,(a,b) in enumerate(zip(hosts,phones)) if a!=b])
    for name,rows in (("host",hosts),("phone",phones)):
        correct = {}
        reader = 0
        for i,(reason,mask,answer,p,ids,text) in enumerate(rows):
            x = meta["examples"][i]
            n = len(x["docs"])
            assert p[0]==1 and len(p)==(113 if n==2 else 98)
            assert b"".join(table[k] for k in p[1:])==f.prompt(x,dict(passage_ids=range(n),history_ids=[]))
            assert t.decode(ids,table).encode().hex()==text and 2 not in ids[:-1]
            if n==2:
                ref = rows[i-i%9][3]
                assert all(p[j]==ref[j] for j in range(len(p)) if j not in (53,61))
            if i%18>=9:
                assert [j for j,(a,b) in enumerate(zip(rows[i-9][3],p)) if a!=b]==([71,79] if n==2 else [56,64])
            reader += (reason,mask,answer)==("supported",n,f"Bus {x['bus']} leaves at {x['target']}.")
            g = f.grade(x,bytes.fromhex(text).decode())
            correct[i] = g=="correct"
            if g=="other":
                print(name,"other",i,bytes.fromhex(text).decode())
        print(name,"source reader",reader,"of",len(rows))
        for j,mode in enumerate(ORDERS):
            indices = range(j,900,9)
            passed = [correct[i] for i in indices]
            print(mode,sum(passed),sum(a and b for a,b in zip(passed[::2],passed[1::2])),
                  "BA vs this",Counter((correct[i-j+1],correct[i]) for i in indices))
        for j,k in ((0,1),(2,3),(4,5),(6,7),(0,2),(0,4),(1,3),(1,5),(2,6),(3,7),(4,6),(5,7)):
            print(ORDERS[j],ORDERS[k],Counter((correct[i+j],correct[i+k],rows[i+j][4]==rows[i+k][4])
                                              for i in range(0,900,9)))


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = plan()
    if action!="check":
        lab = Path(args[0]).resolve()
        assert focus.build(lab)==cfg["build"]
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(cfg,utc=r.now()))
        print(t.sha(OUT/"freeze.json"))
    else:
        meta = t.load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action in ("host","phone"):
            f.inputs,f.OUT,f.COUNT = inputs,OUT,50
            assert sys.modules["study"] is s
            del sys.modules["study"]
            (f.host if action=="host" else f.handset)(lab,meta["examples"],*args[1:])
            assert focus.build(lab)==cfg["build"]
        else:
            assert action in ("seal","check")
            lock = OUT/"records.lock"
            if action=="seal":
                store_pieces(lab,records("host")+records("phone"))
            hashes = {str(p.relative_to(OUT)):t.sha(p) for p in OUT.rglob("*") if p.is_file() and p!=lock}
            if action=="seal":
                s.save(lock,hashes)
            assert hashes==t.load(lock)
            print(t.sha(lock))
            score(meta)
