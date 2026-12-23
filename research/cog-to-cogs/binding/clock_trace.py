"""Second accounting of token transfer and clock choice. No model or ADB."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2]/"build/cog-to-cogs"
sys.path.insert(0,str(HERE.parent/"verification"))
from pieces import prompt

HASHES = {
    "fresh.jsonl":"db4f8bcb5823864aaf7c708c529c22463d7d1a74e82a6992ccf22f9f579f140b",
    "pieces.tsv":"001c0eef633de4f7e13c6a41d2a8aec42380afb7e916d30b2708a3c409caa5db",
    "echo.tsv":"fc2eb8629ca58783dab9eb5da9e24039016a291225748a1c91785a65083c9593",
}
LOCKS = {
    "binding":"5e1b95161a57ad286f75a3ecbf067b5369f8233410546c22aab7928204c98c71",
    "binding-paths":"e8d3e7d49f22c9177b07ebae383c3e56ad546dc86be644f8f6c80cf9fe685d09",
    "binding-origin":"ea507eb8f11fc9820d72d3eb075a5761bee3977209db463eae3640110ca1a84e",
    "binding-routes":"91612a09c8eea3a9820f73c6313ec61a8756f1eec8e17ed1d75aa4bb6d3f69f6",
    "binding-fresh":"0fa9f74b229bcc42aa36be58149cfc52d3ed40c9d1b35b20e66a871856913b49",
    "binding-echo":"09493f2ed0b4e98e47cabfd6d97e51b0f1863d36a29da1f858def3f0dacf8a25",
}


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def vocab(name):
    data = {}
    for row in (HERE/name).read_text().splitlines():
        i,end,hexbytes = row.split("\t")
        assert int(end)==(int(i)==7) and int(i) not in data
        data[int(i)] = bytes.fromhex(hexbytes)
    return data


def decode(ids,pieces):
    assert ids and ids[-1]==7 and 7 not in ids[:-1] and all(i in pieces for i in ids)
    return b"".join(pieces[t] for t in ids[:-1]).decode()


def parse(ids,pieces):
    assert len(ids)==113 and ids[0]==1
    text = b"".join(pieces[i] for i in ids[1:]).decode()
    a,b = text.split("Context:\n")[1].split("\n\nQuestion: ")
    docs = a.splitlines()
    q = b.splitlines()[0]
    assert len(docs)==2 and prompt(dict(question=q,docs=docs),dict(history_ids=[],passage_ids=[0,1])).decode()==text
    who = re.fullmatch(r"What time does bus ([A-Z]) leave\?",q)[1]
    routes = re.fullmatch(r"Bus ([A-Z]) goes to \w+, and bus ([A-Z]) goes to \w+\.",docs[0]).groups()
    s,t,u,v = re.fullmatch(r"On today's schedule ([A-Z]) leaves at (\d\d:\d\d) and ([A-Z]) at (\d\d:\d\d)\.",docs[1]).groups()
    assert set(routes)=={s,u} and s!=u and who in routes and t!=v
    assert all(int(z[:2])<24 and int(z[-2:])<60 for z in (t,v))
    return who,{s:t,u:v}[who],routes.index(who),(s,u).index(who)


def fresh_cases(rows):
    assert len(rows)==600
    pieces = vocab("pieces.tsv")
    for j in range(50):
        group = rows[j*12:j*12+12]
        for side in (0,1):
            name,reason,mask,text,ids = group[side*2]
            who,goal,a,b = parse(ids,pieces)
            assert [name,reason,mask,text]==["reader","supported",2,f"Bus {who} leaves at {goal}."]
            interventions = group[4+side*4:8+side*4]
            observed = {}
            for m,(k,op,tokens,encoded) in zip((-1,0,1,3,31),[group[side*2+1],*interventions]):
                assert (k,op)==(side,m) and decode(tokens,pieces)==bytes.fromhex(encoded).decode()
                observed[m]=tokens
            assert observed[-1]==observed[0]
            sentence = decode(observed[-1],pieces)
            bus,time = re.fullmatch(r"(?:Bus )?([A-Z]) (?:leaves|departs) at (\d\d:\d\d)\.",sentence).groups()
            assert bus==who and time in (pieces[ids[75]].decode()+":"+pieces[ids[77]].decode(),
                                          pieces[ids[82]].decode()+":"+pieces[ids[84]].decode())
            yield dict(prompt=ids,goal=goal,time=time,ok=time==goal,route=a,slot=b,out=observed)


def summarize(rows):
    xs = list(fresh_cases(rows))
    assert len(xs)==100==len({tuple(x["prompt"]) for x in xs})
    for i,x in enumerate(xs):
        for shift,diff in ((1,[71,79]),(2,[53,61]),(3,[53,61,71,79])):
            y = xs[i^shift]
            assert [j for j,(a,b) in enumerate(zip(x["prompt"],y["prompt"])) if a!=b]==diff
            assert (x["goal"]!=y["goal"])==bool(shift&1)
        assert x["out"][3]==x["out"][31]==xs[i^1]["out"][-1]
    print("fresh",Counter((x["route"],x["slot"],x["ok"]) for x in xs))
    print("natural pairs",sum(x["ok"] and y["ok"] for x,y in zip(xs[::2],xs[1::2])))
    print("change in (whole answer, clock)",Counter((x["out"][-1]!=y["out"][-1],x["time"]!=y["time"])
                                                  for x,y in zip(xs[::2],xs[1::2])))
    print("labels only: misses",[i for i,x in enumerate(xs) if x["out"][1]!=xs[i^1]["out"][-1]])
    return xs


def raw():
    for name,h in LOCKS.items():
        path = RAW/name
        assert sha(path/"records.lock")==h
        assert load(path/"records.lock")=={str(p.relative_to(path)):sha(p) for p in path.rglob("*")
                                           if p.is_file() and p!=path/"records.lock"}
    for device in ("host","phone"):
        assert (HERE/"fresh.jsonl").read_bytes()==b"".join((RAW/f"binding-fresh/{device}-{j}.jsonl").read_bytes()
                                                         for j in range(25))
    source = load(RAW/"binding/freeze.json")["rows"]
    fresh = load(RAW/"binding-fresh/freeze.json")["examples"]
    assert [x["prompt"] for x in fresh]==[r[4] for r in ledger("fresh.jsonl") if r[0]=="reader"]
    pieces = vocab("echo.tsv")
    natural = [r["ids"] for r in source]
    answers = []
    for i,x in enumerate(source):
        who,goal,a,b = parse(x["prompt"],pieces)
        text = decode(x["ids"],pieces)
        valid = text==f"Bus {who} leaves at {goal}."
        assert valid==(x["ids"][x["cut"]]==x["goal"])
        if not valid:
            assert a and not b and goal!=decode(x["ids"],pieces)[-6:-1]
        answers.append(valid)
    print("old",sum(answers),"of",len(answers))
    def lines(name):
        path = RAW/("binding-"+name)/(name+".jsonl")
        return list(map(json.loads,path.read_bytes().splitlines()))
    echo = lines("echo")
    assert len(echo)==64*23
    for op in range(4):
        counts = Counter()
        for i in range(64):
            z = echo[64+i*22+op]
            q,f = divmod(op,2)
            assert z[:7]==[i,q,f,0,0,0,0]
            suffix = z[7]
            decode(suffix,pieces)
            target = natural[i^1][2:]
            changed = natural[i][2:]!=target
            if changed:
                assert answers[i] and answers[i^1]
                assert suffix[:6]==natural[i^f][2:8]
            counts[changed,suffix==target,len(suffix)>8]+=1
        print("question,feedback",divmod(op,2),"(changed, donor suffix, longer)",counts)
    # Read the complete margin contrasts without assuming routes.py order.
    main = list(map(json.loads,(RAW/"binding/main.jsonl").read_bytes().splitlines()))
    moved = set()
    for i,j,block,head,op,a,b,ids in main:
        if op!="c" or i^j!=18:
            continue
        assert i not in moved and block==5 and head==(4 if i<32 else 15)
        moved.add(i)
        x,y = main[2*i][5:7]
        assert ((a-b)-(x-y))*(1 if source[j]["goal"]==source[j]["low"] else -1)>0
    assert len(moved)==64
    eligible = {i for i in moved if answers[i] and answers[i^18]}
    transfers = {r[0] for r in main if r[4]=="c" and r[0]^r[1]==18 and r[0] in eligible
                 and r[-1]==natural[r[1]][source[r[0]]["cut"]:]}
    print("numeral keys",len(transfers),"/",len(eligible),"bidirectional",sum(i^18 in transfers for i in transfers)//2)
    rr = load(RAW/"binding-routes/freeze.json")["rows"]
    rg = {(i,op,m):(ids,z) for i,op,m,ids,z in lines("routes")}
    assert len(rg)==2560
    for i,x in enumerate(rr):
        assert rg[i,"3",63]==rg[i^1,"n",0] and rg[i,"0",63]==rg[i,"n",0]
        assert x["ids"]==natural[x["original"]] and x["original"]^12==rr[i^1]["original"]
    for op in "12abklv3":
        print("route",op,"original changes, exact donor",Counter(
            (x["ids"]!=rr[i^1]["ids"],rg[i,op,63][0]==rr[i^1]["ids"]) for i,x in enumerate(rr)))


def ledger(name):
    assert sha(HERE/name)==HASHES[name]
    return list(map(json.loads,(HERE/name).read_bytes().splitlines()))


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in ([],["raw"])
    for k,h in HASHES.items():
        assert sha(HERE/k)==h
    summarize(ledger("fresh.jsonl"))
    if sys.argv[1:]:
        raw()
