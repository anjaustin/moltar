"""Independent record checks. The compact replay needs no model or libraries."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
import tarfile
import re

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2]/"build/cog-to-cogs/transfer"
sys.path.insert(0,str(HERE.parent/"verification"))
from audit import read,turn
from pieces import prompt

SYSTEMS = ("host","phone")
LOCK = "ca508ff657c765fd656bf2125b8eadb03fc7686d306b7cedd7dab34368157665"
FILES = {
    "answers.jsonl":"d0f71f9ea2d5073ff22622254b0341c4805363403f7fd96cb0b4a6646525f431",
    "pieces.tsv":"22cb6d828d419b8333c432a476b6485e02404cf548519ae6c56a56b01b80873c",
}


def digest(data):
    return sha256(data).hexdigest()


def ledgers(root=HERE):
    for name,key in FILES.items():
        assert digest((root/name).read_bytes()) == key
    return list(map(json.loads,(root/"answers.jsonl").read_bytes().splitlines()))


def verify_vocab(cases,lab):
    requests,ids = [],set()
    for system in SYSTEMS:
        for f in sorted((RAW/system).glob("*.json")):
            row = read(f)
            if "trace" not in row:
                continue
            trace = row["trace"]
            ids.update(trace["prompt"]+trace["ids"])
            requests.append((trace,prompt(cases[row["i"]],row["reply"])))
    table = HERE/"pieces.tsv"
    if lab:
        gguf = lab/"LFM2-350M-Q4_0.gguf"
        assert digest(gguf.read_bytes()) == "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796"
        v = sp.run([lab/"pieces",gguf],input=" ".join(map(str,sorted(ids))).encode(),capture_output=True,check=True)
        with table.open("xb") as f:
            f.write(v.stdout.replace(b" ",b"\t"))
    data = {}
    for line in table.read_text().splitlines():
        i,end,text = line.split("\t")
        assert int(end) == (int(i)==7) and int(i) not in data
        data[int(i)] = bytes.fromhex(text)
    assert data.keys() == ids and len(requests)==538
    for t,full in requests:
        assert t["prompt"][0]==1 and t["ids"][-1]==7 and 7 not in t["ids"][:-1]
        assert b"".join(data[i] for i in t["ids"][:-1]).hex() == t["draft"]
        assert b"".join(data[i] for i in t["prompt"][1:]) == full
    print(len(requests),"prompt and draft reconstructions;",len(data),"pieces")


def split(path):
    import reserve
    assert digest(path.read_bytes())==reserve.SHA
    train = set()
    with tarfile.open(path) as f:
        for x in f:
            m = re.fullmatch(r"tasks_1-20_v1-2/en/qa(\d+)_.*_train.txt",x.name)
            if not m or int(m[1]) not in reserve.TASKS:
                continue
            for line in f.extractfile(x).read().decode().splitlines():
                n,stmt=line.split(" ",1)
                if n=="1":
                    facts=[]
                if "\t" not in stmt:
                    facts.append(stmt.strip())
                    continue
                train.add((stmt.split("\t",1)[0].strip()," ".join(facts)))
    data=sorted(reserve.stories(path),key=lambda x:(x["task"],x["line"]))
    assert reserve.encode(data)==(RAW.parent/"reserved/external.jsonl").read_bytes()
    for examples in (data,reserve.selection(data)[::2]):
        ids=[(x["question"],x["story"]) for x in examples]
        print(len(examples),"rows",len(set(ids)),"unique",sum(x in train for x in ids),
              "also in training",len(set(ids)-train),"unique outside training")
    print("over 1600 bytes",sum(len(x["story"].encode())>1600 for x in data))


def compact():
    assert digest((RAW/"freeze.json").read_bytes())=="de4ca1f3537d6ef6c9f6c813f7caf59668c2bd856c095260261f0839678e0d5f"
    assert digest((RAW/"indexes.json").read_bytes())=="4364253299e8f034696e1582e71e8bba5a7658b1d1af3062885201146df72f1a"
    assert digest((RAW/"records.lock").read_bytes())==LOCK
    lock = read(RAW/"records.lock")
    assert set(lock)=={str(p.relative_to(RAW)) for p in RAW.rglob("*") if p.is_file() and p!=RAW/"records.lock"}
    for path,h in lock.items():
        assert digest((RAW/path).read_bytes())==h
    grades = read(RAW/"reviews.json")
    seen = set()
    receipts = {}
    for p in (RAW/"phone").glob("visit-*"):
        cleanup = read(p/"cleanup.json")
        assert cleanup["absent"] and cleanup["before"]["links"]==cleanup["after"]["links"]==[]
        for k in ("before","after"):
            assert cleanup[k]["names"]=="4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
        receipts.update(cleanup["removed"])
    for c in read(RAW/"freeze.json")["panel"]:
        i=c["i"]
        for j,doc in enumerate(c["docs"]):
            assert (RAW/f"inputs/{i}/index/chunk_{j}.txt").read_text()==doc
        item = dict(case=c)
        for system in SYSTEMS:
            row = read(RAW/system/f"{i}-stream.json")
            t,reply = row["trace"],row["reply"]
            draft = bytes.fromhex(t["draft"]).decode()
            key = digest(f"{i}\0{draft}".encode())
            seen.add(key)
            v = grades[key]
            assert v==dict(draft=draft,i=i,grade=v["grade"])
            data = bytes.fromhex(row["snapshot"])
            assert turn(data)==c["history"]+[[c["question"],reply["response"]]]
            if system=="phone":
                assert digest(data)==receipts[f"{i}-stream.v3"]
            assert row["events"]==[dict(type="delta",text=reply["response"]),dict(type="done",result=reply)]
            item[system]=dict(key=key,draft=draft,grade=v["grade"],reply=reply,ids=t["ids"],
                              prompt=digest(json.dumps(t["prompt"]).encode()),snapshot=digest(data),
                              first=row["first_text_ns"],complete=row["complete_ns"],
                              native=t["native_ns"],retrieve=t["retrieve_ns"],reader=t["read_ns"],
                              compare=t["compare_ns"],write=t["write_ns"])
        yield item
    assert grades.keys()==seen


def check(rows):
    assert len(rows)==245
    vocab = {int(i):bytes.fromhex(piece) for i,e,piece in
             (line.split("\t") for line in (HERE/"pieces.tsv").read_text().splitlines())}
    for i,item in enumerate(rows):
        c=item["case"]
        assert c["i"]==i
        assert all(item["phone"][k]==item["host"][k] for k in ("prompt","snapshot","reply"))
        assert (item["phone"]["draft"]!=item["host"]["draft"]) == (i==90)
        for system in SYSTEMS:
            x=item[system]
            assert x["key"]==digest(f"{i}\0{x['draft']}".encode()) and x["grade"] in ("C","U","O")
            assert x["ids"][-1]==7 and 7 not in x["ids"][:-1]
            assert all(t in vocab for t in x["ids"])
            assert b"".join(vocab[t] for t in x["ids"][:-1])==x["draft"].encode()
            assert 0<x["first"]<=x["complete"] and 0<=x["retrieve"]<=x["native"]<=x["complete"]
            assert min(x["reader"],x["write"],x["compare"])>=0
            assert x["reader"]+x["write"]+x["compare"]<=x["native"]
            reply=x["reply"]
            assert reply["response"]==c["expected"] and reply["verification"]["reason"]==c["reason"]
            ids=reply["passage_ids"]
            assert len(set(ids))==len(ids)==reply["passages"]==min(5,len(c["docs"]))
            assert all(0<=j<len(c["docs"]) for j in ids)
            assert reply["history_ids"]==list(range(len(c["history"])))
            assert reply["finish_reason"]=="stop" and reply["stored"] and reply["turn"]==len(c["history"])+1
            v=reply["verification"]
            assert v["mode"]=="strict"
            for k in ("passage_ids","history_ids"):
                assert v[k]==[j for j in reply[k] if j in v[k]]
            if v["reason"]=="supported":
                assert v["decision"]==("keep" if x["draft"]==reply["response"] else "replace")
                assert v["passage_ids"] or v["history_ids"]
                if v["decision"]=="keep":
                    assert x["grade"]=="C"
            elif v["reason"] in ("unknown","tie","missing","conflict"):
                assert v["decision"]=="qualify"
            else:
                assert v["decision"]=="defer" and not v["passage_ids"] and not v["history_ids"]
            if i<200:
                assert v["reason"] in ("supported","conflict","unknown") and v["passage_ids"]
            if 200<=i<232:
                assert (c["draft"],c["grade"])==(x["draft"],x["grade"])
                if c["grade"]=="C":
                    assert v["reason"]==("missing" if i==215 else "supported")
            if i==232:
                assert v["passage_ids"]==[0] and v["decision"]=="keep"
    for system in SYSTEMS:
        for lo,hi in ((0,100),(100,200),(200,216),(216,232),(232,233),(233,245)):
            block=rows[lo:hi]
            success=[]
            counts=Counter()
            for row in block:
                x=row[system]
                y=x["reply"]
                v=y["verification"]
                valid=y["response"]==row["case"]["expected"] and v["reason"]==row["case"]["reason"]
                success.append(valid)
                counts[x["grade"],v["decision"]]+=1
                if not valid:
                    print("failed",system,row["case"]["i"],v["reason"],y["response"])
            print(system,lo,hi,sum(success),dict(counts))
            if hi-lo==100:
                print("medians ns", {k:median(a[system][k] for a in block)
                      for k in ("first","complete","retrieve","reader","compare","write","native")},
                      "residual",median(x[system]["complete"]-x[system]["native"]+x[system]["write"] for x in block))
                for arm,bits in (("strict",success),("natural",[a[system]["grade"]=="C" for a in block])):
                    print(arm,"pairs",sum(a and b for a,b in zip(bits[::2],bits[1::2])),
                          "even/odd",sum(bits[::2]),sum(bits[1::2]))
    for k in ("prompt","ids","draft","reply","snapshot"):
        print(k,"differences",[r["case"]["i"] for r in rows if r["host"][k]!=r["phone"][k]])


if __name__=="__main__":
    assert __debug__
    sys.path.insert(0,str(HERE))
    path=HERE/"answers.jsonl"
    if len(sys.argv)>1 and sys.argv[1]=="split":
        split(Path(sys.argv[2]))
    elif len(sys.argv)>1 and sys.argv[1]=="vocab":
        verify_vocab(read(RAW/"freeze.json")["panel"],Path(sys.argv[2]))
    else:
        assert sys.argv[1:] in ([],["write"],["raw"])
        if sys.argv[1:]:
            verify_vocab(read(RAW/"freeze.json")["panel"],None)
            observed=list(compact())
            if sys.argv[1]=="write":
                with path.open("x") as f:
                    for row in observed:
                        print(json.dumps(row,separators=(",",":")),file=f)
        rows=ledgers()
        if sys.argv[1:]:
            assert observed==rows
        check(rows)
