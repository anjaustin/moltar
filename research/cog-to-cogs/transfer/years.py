"""Question-conditioned date proposals and complete, independently recorded drafts."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clauses
import copy_test as model
import prose

OUT = model.OUT.parent/"years"
DEV = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
FILES = {"dev-v2.0.json":prose.DATA,"train-v2.0.json":clauses.TRAIN,"dev-v1.1.json":DEV}
START = re.compile(r"^(?:in )?(?:which|what) year\b",re.I)
NUMBER = re.compile(r"(?<![\w,.])(?:[12]\d{3}|[1-9]\d{2})(?!\w|[,.]\d)")
STOP = set("a an the and that of to be is are was were has have had did do does in on at by for as from with".split())
VETO = re.compile(r"\b(?:never|no|not|except|if|would|could|might|about|approximately|around|planned|proposed|before|after)\b",re.I)


def words(s):
    def stem(x):
        for ending in ("ing","ed","es","s"):
            if len(x)>=len(ending)+4 and x.endswith(ending):
                return x[:-len(ending)]
        return x
    return {stem(x) for x in re.findall(r"[^\W_]+",s.casefold()) if x not in STOP}


def predict(q,p):
    needed = words(START.sub("",q))
    scores = defaultdict(int)
    linked = set()
    for sentence in re.split(r"(?<=[.!?;])\s+",p):
        years = set(NUMBER.findall(sentence))
        if not years:
            continue
        same = needed & words(sentence)
        for y in years:
            scores[y] = max(scores[y],len(same))
        if same==needed and len(needed)>=2 and len(years)==1 and not VETO.search(q+" "+sentence):
            linked.update(years)
    best = {k for k,v in scores.items() if v and v==max(scores.values())}
    return [next(iter(xs)) if len(xs)==1 else "" for xs in (scores,best,linked)]


def rank(row):
    i,q,p,_ = row
    return model.digest(q+"\0"+p),i


def select(root):
    assert all(prose.digest(root/k)==v for k,v in FILES.items())
    qs,paragraphs = set(),set()
    subsets = []
    groups = defaultdict(lambda:defaultdict(list))
    for name in list(FILES)[:2]:
        candidates = []
        for row in prose.cases(prose.load(root/name)):
            i,q,p,labels = row
            qs.add(q)
            paragraphs.add(p)
            if START.match(q):
                groups[p][bool(labels)].append(row)
                candidates.append(row)
        subsets.append(sorted(candidates,key=rank))
    quotes = model.OUT/"freeze.json"
    assert prose.digest(quotes)=="835ccf2e038ed0fe630fa94fa9f7f3f034b1f49b3b9fe2fc6fbf928da5e47234"
    seen = {p for _,q,p in prose.load(quotes)["panel"]}
    shared = sorted((p for p,g in groups.items() if len(g)==2 and model.digest(p) not in seen),key=model.digest)
    paired = [min(groups[p][b],key=rank) for p in shared[:50] for b in (True,False)]
    original = []
    eligible = 0
    for article in prose.load(root/"dev-v1.1.json")["data"]:
        for para in article["paragraphs"]:
            p = para["context"]
            for obj in para["qas"]:
                q = obj["question"]
                if q in qs or p in paragraphs:
                    continue
                eligible += 1
                if START.match(q):
                    original.append((obj["id"],q,p,sorted({a["text"] for a in obj["answers"]})))
    original.sort(key=rank)
    assert eligible==4580 and [len(x) for x in [*subsets,original,paired]]==[268,4055,138,100]
    assert len({r[0] for r in original+paired})==238
    assert all(len(v.encode())<8192 for _,q,p,_ in original+paired for v in (q,p))
    return [*subsets,original,paired],len(shared)


def freeze(groups,n):
    files = ("YEARS.md","years.py","clauses.py","frames.py","prose.py","copy_test.py","copy_probe.c",
             "../binding/read.c","../../memory/prompt_builder.h")
    return dict(source={k:prose.digest(HERE/k) for k in files},datasets=FILES,eligible_pairs=n,
                panels=[[[i,model.digest(q),model.digest(p)] for i,q,p,_ in rows] for rows in groups])


def collect(lab,groups):
    rows = groups[2]+groups[3]
    proposals = [[i,*predict(q,p)] for g in groups[:3] for i,q,p,_ in g]
    prose.save(OUT/"dates.json",proposals)
    for key,requests in (("copy-san",rows[:2]+rows[138:140]),("copy-probe",rows)):
        with (OUT/(key+".jsonl")).open("xb") as dst,(lab/("years-"+key+".log")).open("xb") as log:
            payload = b"".join(str(len(s)).encode()+b"\n"+s for _,q,p,_ in requests for s in (q.encode(),p.encode()))
            sp.run([lab/key,lab/model.GEN],input=payload+b"0\n",stdout=dst,stderr=log,check=True)
    used = sorted({i for prompt,ids,_ in observations("copy-probe") for i in prompt+ids})
    with (OUT/"pieces.txt").open("xb") as dst:
        sp.run([lab/"pieces",lab/model.GEN],input=" ".join(map(str,used)).encode(),stdout=dst,stderr=sp.PIPE,check=True)


def observations(name):
    return list(map(json.loads,(OUT/(name+".jsonl")).read_bytes().splitlines()))


def score(rows,dates,drafts=None,pairs=False):
    names = ["unique","overlap","linked"]
    if drafts is not None:
        names.extend(["model","agree-overlap","agree-linked"])
    print(len(rows),"questions,",sum(bool(x[3]) for x in rows),"answerable")
    result = {}
    for k,name in enumerate(names):
        tally = Counter()
        ok = []
        for i,q,p,labels in rows:
            alt = dates[i]
            text = drafts[i] if drafts is not None else ""
            if k<3:
                answer = alt[k]
            elif k==3 or text==model.UNKNOWN or text==alt[k-3]:
                answer = text
            else:
                answer = ""
            proposed = bool(answer) and answer!=model.UNKNOWN
            hit = proposed and answer in labels
            unknown = answer==model.UNKNOWN and not labels
            tally["exact"] += hit
            tally["normalized"] += proposed and clauses.normalized(answer) in {clauses.normalized(a) for a in labels}
            tally["other"] += proposed and bool(labels) and not hit
            tally["impossible proposal"] += proposed and not labels
            tally["unknown"] += unknown
            tally["missed answerable"] += bool(labels) and not proposed
            tally["lost exact"] += text in labels and not hit
            ok.append(hit or unknown)
        tally["total"] = sum(ok)
        if pairs:
            tally["pairs"] = sum(a and b for a,b in zip(ok[::2],ok[1::2]))
        print(name,dict(tally))
        result[name] = dict(tally)
    return result


def check(groups):
    saved = prose.load(OUT/"dates.json")
    assert saved==[[i,*predict(q,p)] for g in groups[:3] for i,q,p,_ in g]
    dates = {i:v for i,*v in saved}
    assert len(dates)==len(saved)
    table = {int(i):bytes.fromhex(x) for i,e,x in (s.split(" ") for s in
             (OUT/"pieces.txt").read_text().splitlines()) if int(e)==(int(i)==7)}
    records = observations("copy-probe")
    assert len(records)==238 and observations("copy-san")==records[:2]+records[138:140]
    assert set(table)=={j for prefix,ids,_ in records for j in prefix+ids}
    drafts = {}
    for (i,q,p,_),(prefix,ids,text) in zip(groups[2]+groups[3],records):
        assert prefix[0]==1 and ids[-1]==7 and not {2,7}.intersection(ids[:-1])
        assert b"".join(table[j] for j in prefix[1:])==model.surface(q,p)
        raw = b"".join(table[j] for j in ids[:-1])
        assert raw.hex()==text and i not in drafts
        drafts[i] = raw.decode()
    print(len(table),"pieces;",len(drafts),"complete generations; four matching sanitizer cases")
    for key,rows in zip(("dev2","train2","new100","new138","paired"),[*groups[:2],groups[2][:100],*groups[2:]]):
        print(key)
        score(rows,dates,None if key.endswith("2") else drafts,key=="paired")


if __name__=="__main__":
    assert __debug__
    action,root,*args = sys.argv[1:]
    groups,n = select(Path(root))
    cfg = freeze(groups,n)
    if action!="check":
        lab = Path(args[0]).resolve()
        cfg["build"] = model.build(lab)
    if action=="freeze":
        OUT.mkdir()
        prose.save(OUT/"freeze.json",dict(cfg,utc=datetime.now(timezone.utc).isoformat()))
        print(prose.digest(OUT/"freeze.json"),n,flush=True)
    else:
        meta = prose.load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action=="run":
            collect(lab,groups)
            assert model.build(lab)==meta["build"] and freeze(*select(Path(root)))["source"]==meta["source"]
            prose.save(OUT/"records.lock",{k.name:prose.digest(k) for k in OUT.iterdir()})
        else:
            assert action=="check"
        print(prose.digest(OUT/"records.lock"))
        assert prose.load(OUT/"records.lock")=={k.name:prose.digest(k) for k in OUT.iterdir() if k.name!="records.lock"}
        check(groups)
