"""Post-collection route-order contrasts on the original 64 decisions.

Products here use the stored binary32 queries and binary16 keys in
binary64 arithmetic. The CPU replay with actual kernel rounding is a
different measurement (operands.c). No surrogate logits are generated.
"""
from collections import Counter
from math import fsum
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t


def operands(rows,raw):
    queries,keys = [],[]
    with raw.open("rb") as f:
        for x in rows:
            queries.append(struct.unpack("<64f",f.read(256)))
            k = [struct.unpack("<128e",f.read(256))[:64] for _ in range(113+x["cut"])]
            pos = 70+x["cut"]
            keys.append([a-b for a,b in zip(k[pos],k[pos+7])])
            assert len(f.read(256))==256
        assert not f.read()
    return queries,keys


def contrast():
    base = t.RAW/"binding"
    assert t.sha(base/"records.lock")==t.LOCKS["binding"]
    for name,h in t.load(base/"records.lock").items():
        assert t.sha(base/name)==h
    rows = t.load(base/"freeze.json")["rows"]
    main = list(map(t.json.loads,(base/"main.jsonl").read_bytes().splitlines()))
    queries,keys = operands(rows,base/"main.bin")
    def margin(i,j):
        return fsum(q*k for q,k in zip(queries[i],keys[j]))/8
    def output(i):
        line = main[2*i]
        assert line[:5]==[i,i,-1,0,"n"] and line[7]==rows[i]["ids"][rows[i]["cut"]:]
        return line[5]-line[6]
    for change,name in ((12,"labels"),(4,"both clauses"),(8,"destinations")):
        counts = Counter()
        for i,x in enumerate(rows):
            j = i^change
            y = rows[j]
            assert x["docs"][1]==y["docs"][1] and x["goal"]==y["goal"]
            assert x["prompt"][66:]==y["prompt"][66:]
            if change==12:
                assert [k for k,(a,b) in enumerate(zip(x["prompt"],y["prompt"])) if a!=b] in ([53,60],[53,61])
            who,_,route,slot = t.parse(y["prompt"],t.vocab("echo.tsv"))
            assert who in "KM" and y["prompt"][70+y["cut"]+7*slot]==x["goal"]
            sign = 1 if route==0 else -1
            for what,q,k in (("keys",i,j),("query",j,i),("joint",j,j)):
                counts[what]+=sign*(margin(q,k)-margin(i,i))>0
            # Convert ordinal position to the token at that position before
            # interpreting a change in low-minus-high model logits.
            goal = y["prompt"][70+y["cut"]+7*route]
            assert goal in (x["low"],x["high"])
            counts["choice margin"]+=(output(j)-output(i))*(1 if goal==x["low"] else -1)>0
            a,b = (v["ids"][v["cut"]]==v["goal"] for v in (x,y))
            counts["fixed"]+=b and not a
            counts["broken"]+=a and not b
        print(name,dict(counts))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==1
    contrast()
