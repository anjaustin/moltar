"""Post-collection bounds on releasing the unverified draft.

The oracle may see all earlier grades when choosing its policy. A live
comparison gets just the stated inputs. No labels, fitted policies or
alternative answers enter chat.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import recount

SIGNALS = ("copy","source","probability","order","dependence","first_only",
           "aligned","primary","primary_probability")


def bounds(cases):
    """Enumerate attainable (complete, unsupported, omissions) by equal inputs."""
    groups = defaultdict(Counter)
    for signature,grade in cases:
        assert grade in ("C","U","O")
        groups[signature][grade] += 1
    outcomes = Counter({(0,0,0):1})
    for g in groups.values():
        # One decision for this entire group: withhold, or release.
        new = outcomes.copy()
        for (c,u,o),n in outcomes.items():
            new[c+g["C"],u+g["U"],o+g["O"]] += n
        outcomes = new
    assert sum(outcomes.values())==2**len(groups)
    total = tuple(sum(g[k] for g in groups.values()) for k in ("C","U","O"))
    safe = max(c for c,u,o in outcomes if u==o==0)
    required = tuple(sum(g[k] for g in groups.values() if g["C"]) for k in ("U","O"))
    assert (total[0],*required) in outcomes
    assert all(u>=required[0] and o>=required[1] for c,u,o in outcomes if c==total[0])
    return len(groups),total,safe,required


def rejected(rows,device):
    old = rows[200:232]
    extra = rows[233:245]
    assert [x["case"]["i"] for x in old+extra]==[*range(200,232),*range(233,245)]
    def eligible(records,decision):
        for item in records:
            answer = item[device]
            flag = answer["reply"]["verification"]
            if flag["decision"]==decision:
                yield flag["reason"],answer["grade"]
    common = list(eligible(old+extra,"qualify"))
    missing = [(k,g) for k,g in common if k=="missing"]
    assert missing==[("missing","C"),("missing","U")]
    assert [x["case"]["i"] for x in old+extra if x[device]["reply"]["verification"]["reason"]=="missing"]==[215,238]
    assert rows[215]["case"]["docs"]==rows[215]["case"]["history"]==[]
    assert rows[215][device]["draft"]==rows[232][device]["reply"]["response"]
    assert rows[232][device]["reply"]["verification"]["passage_ids"]==[0]
    return [bounds(eligible(panel,"defer")) for panel in (old[:16],old[16:],extra)]+[bounds(missing)]


def manifold():
    folder = recount.RAW.parent/"transfer-diagnostic"
    lock = folder/"records.lock"
    assert recount.digest(lock.read_bytes())=="e559432e78ca3785aca6e258fbe690d9e4febb99e16019340f8e1bf7b4b02ebd"
    assert all(recount.digest((folder/k).read_bytes())==v for k,v in recount.read(lock).items())
    data = (HERE.parent/"manifold.jsonl").read_bytes()
    assert recount.digest(data)==recount.read(folder/"freeze.json")["panel"]
    rows = list(map(json.loads,data.splitlines()))
    decisions = recount.read(folder/"0.json")
    assert len(rows)==len(decisions)==120
    cases = []
    for i,(q,(a,b)) in enumerate(zip(rows,decisions)):
        assert q["i"]==i and a[:2]==b[:2]
        if a[1]!="defer":
            continue
        assert a==b and a[0] in ("question","source") and a[2]=="0"
        assert q["signals"].keys()==set(SIGNALS)
        flags = tuple(q["signals"][k] for k in SIGNALS)
        assert all(type(x) is bool for x in flags)
        grade = {"S":"C","C":"U","C!":"U","M":"O"}[q["grade"]]
        cases.append((a[0],flags,q["question"],q["draft"],grade))
    assert len(cases)==87
    assert len({(q["question"],q["draft"],tuple(q["signals"].values())) for q in rows[96:100]})==1
    assert [q["grade"] for q in rows[96:100]]==["S","S","C","C"]
    return [bounds((case[:n],case[-1]) for case in cases) for n in (1,2,4)]


def run():
    rows = recount.ledgers()
    first,second = (rejected(rows,device) for device in recount.SYSTEMS)
    assert first==second
    print("distinct inputs; release-all correct/unsupported/omitted; safe ceiling; required errors/omissions")
    for name,summary in zip(("first panel","second panel","controls","missing evidence"),first):
        print(name,summary)
    results = manifold()
    for name,summary in zip(("reason","reason and nine flags","also question and draft"),results):
        print(name,summary)
    return first,results


if __name__=="__main__":
    assert __debug__
    run()
