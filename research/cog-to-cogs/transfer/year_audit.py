"""What could an oracle choosing among the four recorded proposals achieve?

Post-collection diagnostic only. Include even the wrong answers in the
candidate pool. Compare the complete set against the supplied references;
no alteration of the frozen scores, no new inference.
"""
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import years

LOCK = "4dd653f9056c0584fe366df821f545232fbcbd230056d6f96955f9847d1b3784"


def verify():
    load,digest = years.prose.load,years.prose.digest
    out = years.OUT
    assert digest(out/"records.lock")==LOCK
    assert load(out/"records.lock")=={p.name:digest(p) for p in out.iterdir() if p.name!="records.lock"}
    meta = load(out/"freeze.json")
    assert all(digest(HERE/k)==v for k,v in meta["source"].items())
    assert meta["build"]==load(years.model.OUT/"freeze.json")["build"]
    dev,train,new,pairs = meta["panels"]
    assert list(map(len,meta["panels"]))==[268,4055,138,100]
    assert all(pairs[j][2]==pairs[j^1][2] for j in range(100))
    assert len({p for i,q,p in pairs})==50 and len({q for i,q,p in new})==138
    assert not {p for i,q,p in pairs}&{p for i,q,p in load(years.model.OUT/"freeze.json")["panel"]}
    assert not {q for i,q,p in new}&{q for i,q,p in dev+train}
    assert not {p for i,q,p in new}&{p for i,q,p in dev+train}
    spans = load(out/"dates.json")
    assert [x[0] for x in spans]==[x[0] for x in dev+train+new]
    table = {int(i):bytes.fromhex(x) for i,e,x in (s.split(" ") for s in
             (out/"pieces.txt").read_text().splitlines()) if int(e)==(int(i)==7)}
    records = years.observations("copy-probe")
    assert len(table)==6331 and len(records)==238
    assert years.observations("copy-san")==[records[i] for i in (0,1,138,139)]
    answers = {}
    for (i,q,p),(prompt,ids,text) in zip(new+pairs,records):
        assert prompt[0]==1 and ids[-1]==7 and not {2,7}.intersection(ids[:-1])
        raw = b"".join(table[j] for j in ids[:-1])
        assert raw.hex()==text and raw
        answers[i] = raw.decode()
    return {i:v for i,*v in spans},answers


def ceiling(rows,dates,answers):
    best = []
    direct = Counter()
    for i,q,p,labels in rows:
        quoted = answers[i]
        available = set(dates[i])|{quoted}
        success = bool(available.intersection(labels)) if labels else quoted==years.model.UNKNOWN
        best.append(success)
        if labels:
            direct[quoted in labels,dates[i][1] in labels] += 1
    return sum(best),sum(a and b for a,b in zip(best[::2],best[1::2])),direct


def run(root):
    dates,answers = verify()
    groups,n = years.select(root)
    assert n==540 and years.freeze(groups,n)["panels"]==years.prose.load(years.OUT/"freeze.json")["panels"]
    for label,rows in (("first 100",groups[2][:100]),("all new",groups[2]),("same paragraph",groups[3])):
        total,pairs,counts = ceiling(rows,dates,answers)
        print(label,"oracle",total,"pairs",pairs if label=="same paragraph" else "n/a",
              "model and overlap",dict(counts))
    for i,q,p,refs in groups[2]+groups[3]:
        unique,overlap,linked = dates[i]
        if (answers[i]==overlap or linked) and (overlap and overlap not in refs):
            print(i,"model",answers[i],"overlap",overlap,"linked",linked,"labels",refs)


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2
    run(Path(sys.argv[1]))
