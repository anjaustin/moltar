"""Replay the sealed origin run. The original sanitizer check passed just
two row descriptors to the reader of the 64-case operand file. That reader
rightly rejected trailing bytes. Compare the subset to the already verified
main rows by (case, intervention), including their exact key bytes.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import origin as o


def check(out):
    assert o.s.digest(out/"freeze.json") == "f64b1b889dd184f055e42b496d489d2f1ed27bd39c5635c6acd2b05b79f6aec0"
    assert o.s.digest(out/"records.lock") == "ea507eb8f11fc9820d72d3eb075a5761bee3977209db463eae3640110ca1a84e"
    assert json.loads((out/"records.lock").read_bytes()) == {
        p.name:o.s.digest(p) for p in out.iterdir() if p.name!="records.lock"}
    rows = o.plan()
    meta = json.loads((out/"freeze.json").read_bytes())
    assert meta["source"] == o.sources() and meta["rows"] == rows
    data = o.records(out,"origin",rows)
    def order(n):
        return ([(i,-1) for i in range(n)]+[(i,m) for i in range(n) for m in
            (range(34) if i%2==0 else (0,1,30,31,32,33))])
    assert list(data) == order(64)
    san = list(map(json.loads,(out/"origin-san.jsonl").read_bytes().splitlines()))
    assert [(i,m) for i,m,ids in san] == order(2)
    assert all(data[i,m][0] == ids for i,m,ids in san)
    assert (out/"origin-san.bin").read_bytes() == b"".join(data[i,m][1] for i,m,ids in san)
    print(len(data),"main;",len(san),"sanitizer matches")
    o.score(rows,data)


if __name__ == "__main__":
    assert __debug__
    check(o.RAW.parent/"binding-origin")
