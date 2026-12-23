"""Post-collection audit only. Do not alter the declared grades or inputs."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyze as a


def check(path):
    assert a.r.sha(a.OUT/"records.lock")==a.SEAL
    assert a.r.load(a.OUT/"records.lock")==a.collect.inventory()
    groups = list(a.c.phases(path))
    for tool in a.lock.READERS:
        old, new = [], []
        for group,step,rows in groups:
            if group not in ("old3","transfer"):
                continue
            batch = group,step,rows
            rec = a.r.load(a.OUT/"host"/f"{tool}-{group}-{step}.json")
            initial = list(a.grade.evaluate(batch,rec))
            if group=="old3":
                assert rows[50]["key"]=="nfl_2243"
                events = rows[50]["events"]
                assert events[4]==(715,35)
                alt = rows.copy()
                alt[50] = dict(rows[50],events=events[:4]+events[5:])
                old.append(initial)
                new.append(list(a.grade.evaluate((group,step,alt),rec)))
                if step==0:
                    values = [f[1] for f in initial[56]["facts"] if f[0]=="made"]
                    print(tool,"461: (count, sum) as stored and by distinct value",
                          (len(values),sum(values)),(len(set(values)),sum(set(values))))
            else:
                # The table can supply data absent in the story. Change
                # chronological first/last only; still cite first numeric spans.
                changes = []
                for j,x in enumerate(rows):
                    if x["group"]!="partial":
                        continue
                    links = dict(x["witnesses"])
                    order = sorted(x["events"],key=lambda ev:links.get(ev[0],ev[0]))
                    for k in (2,3):
                        row = rec["replies"]["seven"][j*7+k]
                        alt = a.grade.decision(row,rec["loaded"][j],order,a.c.p.OPS[k])
                        prior = initial[j]["seven"][k]
                        if prior!=alt:
                            changes.append((x["key"],a.c.p.OPS[k],prior,alt))
                print(tool,"partial accounts, table row order, changes:",changes)
        for label,(x,y) in (("declared",old),("exclude disputed kick",new)):
            z = a.grade.total(x+y)
            print(tool,label,z["primary"]["pass"],"supported,",a.grade.pairs(x,y),"pairs,",
                  z["seven"]["pass"],"additional operations")


if __name__=="__main__":
    if not __debug__:
        sys.exit("Assertions required")
    check(Path(sys.argv[1]))
