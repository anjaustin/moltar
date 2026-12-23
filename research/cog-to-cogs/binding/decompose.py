"""Post-collection test of the subject × label interaction in the saved reads."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]/"build/cog-to-cogs/binding"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    assert digest(p) == "c800f18e1162ea4301dc44381c90ccd62b64f7beec08a7e4df6ed78a325f54b3"
    rec = list(map(json.loads,p.read_bytes().splitlines()))
    assert len(rec) == 256
    z = {}
    for k,(i,j,values,diff) in enumerate(rec):
        assert i == k//4 and j == i ^ (0,18,1,19)[k%4] and diff == 0
        p = 75 if i < 32 else 77
        assert len(values) == (p+43 if i == j else p+8)
        # Restore the binary32 products printed with nine significant digits.
        z[i,j] = struct.unpack(f"<{len(values)}f",struct.pack(f"<{len(values)}f",*values))
    return z


def analyze(data, rows):
    assert len(rows) == 64
    for start in (0,32):
        field = "hour" if start == 0 else "minute"
        p = 75 if not start else 77

        def margin(i,j):
            return data[i,j][p]-data[i,j][p+7]

        for order in (0,1):
            counts = Counter()
            gaps = []
            for i in range(start,start+32):
                c = rows[i]
                t,a,r,s,bus = c["bits"]
                assert i == start+16*t+8*a+4*r+2*s+bus and c["field"] == field
                if order != r:
                    continue
                assert rows[i^18]["goal"] != c["goal"]
                assert [k for k,(x,y) in enumerate(zip(c["prompt"],rows[i^18]["prompt"])) if x!=y] == [71,79]
                assert [k for k,(x,y) in enumerate(zip(c["prompt"],rows[i^1]["prompt"])) if x!=y] == [95]
                assert data[i,i][:p+8] == data[i,i^1] and data[i,i^18] == data[i,i^19]
                assert c["prompt"][p+7*(s^bus)] == c["goal"]
                m = margin(i,i)
                assert m and data[i,i].index(max(data[i,i])) in (p,p+7)
                correct = c["ids"][c["cut"]] == c["goal"]
                sign = 1 if s == bus else -1
                counts["correct",correct,"selects_target",sign*m>0] += 1
                d = m-margin(i,i^18)
                counts["label shift"] += sign*d > 0
                counts["asked shift"] += sign*(m-margin(i^1,i)) > 0
                if not bus and not s:
                    # Same two numbers. Two caches (KM or MK) × two
                    # independently obtained queries (K or M).
                    gap = d-(margin(i^1,i)-margin(i^1,i^18))
                    gaps.append(gap)
            print(field,order,dict(counts),"KM-MK interaction",gaps)


if __name__ == "__main__":
    assert __debug__
    raw = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    assert digest(raw/"freeze.json") == "8165744f2eacab31194e91ab2882ab98cac7d4e39e4d185ffa795a57d4e65b14"
    analyze(load(HERE/"operands.jsonl"),json.loads((raw/"freeze.json").read_bytes())["rows"])
