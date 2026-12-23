"""Matched human-written questions with literal substitutions and deletion."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clauses
import prose

OUT = HERE.parents[2]/"build/cog-to-cogs/quotes"
GEN = "LFM2-350M-Q4_0.gguf"
EDIT = ("Velorin","Neraval")
UNKNOWN = "UNKNOWN"
INSTRUCTION = ("Copy the shortest complete answer exactly from the context. "
               "If the answer is not in the context, write UNKNOWN. Give only the answer.")


def digest(s):
    return sha256(s.encode()).hexdigest()


def select(path):
    assert prose.digest(path)==prose.DATA
    groups = defaultdict(lambda:defaultdict(list))
    for i,q,p,labels in prose.cases(prose.load(path)):
        groups[p][bool(labels)].append((digest(q),i,q,p,labels))
    eligible = sorted((p for p in groups if len(groups[p])==2),key=digest)
    rows = [min(groups[p][k])[1:] for p in eligible[:50] for k in (True,False)]
    assert len(rows)==len({i for i,*_ in rows})==100
    for i,q,p,a in rows:
        assert q and p and all(v not in q+p for v in EDIT)
        assert "\0" not in q+p and max(len(v.encode()) for v in (p,q))<8176
    return rows


def config(rows):
    files = ("copy_test.py","copy_probe.c","COPY.md","prose.py","clauses.py","frames.py",
             "../binding/read.c","../../memory/prompt_builder.h","../verification/pieces.c")
    return dict(source={k:prose.digest(HERE/k) for k in files},dataset=prose.DATA,
                panel=[[i,digest(q),digest(p)] for i,q,p,_ in rows])


def build(lab):
    ref = OUT.parent/"binding-fresh/freeze.json"
    assert prose.digest(ref)=="04b8a7a682999bf0cc50e53f5f469ba8979c0de1c50bf2140067f73d080e59bd"
    expected = {k:v for k,v in prose.load(ref)["build"].items() if k in (GEN,"pieces") or k.endswith(".dylib")}
    assert all(prose.digest(lab/k)==v for k,v in expected.items())
    return {**expected,**{k:prose.digest(lab/k) for k in ("copy-probe","copy-san")}}


def edits(q,p,s):
    if s==UNKNOWN or not any(c.isalnum() for c in s) or s.casefold() in q.casefold():
        return []
    spans = list(re.finditer(r"(?<!\w)"+re.escape(s)+r"(?!\w)",p))
    if len(spans)!=1:
        return []
    a,b = spans[0].span()
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)",p)]
    left = max([0]+[i for i in ends if i<=a])
    right = min([len(p)]+[i for i in ends if i>=b])
    if any(a<i<b for i in ends):
        return []
    return [p[:a]+v+p[b:] for v in EDIT]+[p[:left]+p[right:]]


def surface(q,p):
    return ("<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. "
            "Answer based on the provided reference information when available. "
            "If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n"
            f"<|im_start|>user\nContext:\n{p}\n\nQuestion: {q}\n{INSTRUCTION}<|im_end|>\n"
            "<|im_start|>assistant\n").encode()


def experiment(rows,ask):
    for i,q,p,labels in rows:
        answer = ask(i,0,q,p)
        changed = [ask(i,k+1,q,v) for k,v in enumerate(edits(q,p,answer))]
        yield i,answer,changed


def collect(lab,name,rows):
    with (OUT/(name+".jsonl")).open("xb") as dst,(lab/(name+".log")).open("xb") as log:
        with sp.Popen([lab/name,lab/GEN],stdin=sp.PIPE,stdout=sp.PIPE,stderr=log) as proc:
            def ask(i,k,q,p):
                for s in (q.encode(),p.encode()):
                    proc.stdin.write(f"{len(s)}\n".encode()+s)
                proc.stdin.flush()
                line = proc.stdout.readline()
                prompt,ids,answer = json.loads(line)
                assert prompt[0]==1 and ids[-1]==7 and 7 not in ids[:-1]
                dst.write((json.dumps([i,k,prompt,ids,answer],separators=(",",":"))+"\n").encode())
                dst.flush()
                return bytes.fromhex(answer).decode()
            list(experiment(rows,ask))
            proc.stdin.write(b"0\n")
            proc.stdin.close()
            assert not proc.stdout.read() and proc.wait()==0


def score(rows,observations):
    results = []
    for level in range(4):
        passed = []
        counts = Counter()
        for (i,q,p,labels),(j,s,control) in zip(rows,observations):
            assert i==j and len(control) in (0,3)
            proposed = s!=UNKNOWN and (not level or bool(control))
            if level>=2:
                proposed &= control[:2]==list(EDIT)
            if level>=3:
                proposed &= control[-1:]==[UNKNOWN]
            if labels:
                counts["exact"] += proposed and s in labels
                counts["normalized"] += proposed and clauses.normalized(s) in {clauses.normalized(a) for a in labels}
                counts["miss"] += proposed and s not in labels
                counts["lost exact"] += not proposed and s in labels
                passed.append(proposed and s in labels)
            else:
                counts["false approval"] += proposed
                counts["unknown"] += s==UNKNOWN
                passed.append(s==UNKNOWN)
            counts["deferred"] += s!=UNKNOWN and not proposed
        assert len(passed)==100
        counts["correct"] = sum(passed)
        counts["pairs"] = sum(a and b for a,b in zip(passed[::2],passed[1::2]))
        results.append(dict(counts))
    return results


def check(rows):
    path = OUT/"copy-probe.jsonl"
    record = list(map(json.loads,path.read_bytes().splitlines()))
    san = list(map(json.loads,(OUT/"copy-san.jsonl").read_bytes().splitlines()))
    assert san==[x for x in record if x[0] in (rows[0][0],rows[1][0])]
    table = {int(i):bytes.fromhex(b) for i,e,b in
             (line.split(" ") for line in (OUT/"pieces.txt").read_text().splitlines()) if int(e)==(int(i)==7)}
    assert set(table)=={k for i,j,p,o,t in record for k in p+o}
    it = iter(record)
    def ask(i,k,q,p):
        j,m,prompt,ids,text = next(it)
        assert (i,k)==(j,m) and prompt[0]==1 and ids[-1]==7 and 7 not in ids[:-1]
        assert b"".join(table[v] for v in prompt[1:])==surface(q,p)
        answer = b"".join(table[v] for v in ids[:-1])
        assert answer.hex()==text
        return answer.decode()
    observations = list(experiment(rows,ask))
    assert not list(it)
    print(len(record),"runs;",len(san),"sanitizer;",len(table),"pieces")
    for name,c in zip(("quote","unique","substituted","deleted"),score(rows,observations)):
        print(name,c)


if __name__=="__main__":
    assert __debug__
    action,path,*args = sys.argv[1:]
    rows = select(Path(path))
    meta = config(rows)
    if action!="check":
        lab = Path(args[0]).resolve()
        meta["build"] = build(lab)
    if action=="freeze":
        OUT.mkdir()
        prose.save(OUT/"freeze.json",dict(meta,utc=datetime.now(timezone.utc).isoformat()))
        print(prose.digest(OUT/"freeze.json"),flush=True)
    else:
        saved = prose.load(OUT/"freeze.json")
        assert all(saved[k]==v for k,v in meta.items())
        if action=="run":
            collect(lab,"copy-san",rows[:2])
            collect(lab,"copy-probe",rows)
            records = map(json.loads,(OUT/"copy-probe.jsonl").read_bytes().splitlines())
            used = sorted({k for i,j,p,o,t in records for k in p+o})
            with (OUT/"pieces.txt").open("xb") as dst:
                sp.run([lab/"pieces",lab/GEN],input=" ".join(map(str,used)).encode(),stdout=dst,stderr=sp.PIPE,check=True)
            assert build(lab)==saved["build"] and config(rows)["source"]==saved["source"]
            prose.save(OUT/"records.lock",{p.name:prose.digest(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        assert prose.load(OUT/"records.lock")=={p.name:prose.digest(p) for p in OUT.iterdir() if p.name!="records.lock"}
        print(prose.digest(OUT/"records.lock"))
        check(rows)
