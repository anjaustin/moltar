"""Attach byte offsets to my signed transcription. Never run in the reader."""
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import review as v

LOCK = "a3e0a165363f81807caa3ba9e768664b49e9f3222fb9e75ba74f468eddce96d4"


def positions(data):
    lines = (HERE/"second.txt").read_text().splitlines()
    docs = list(v.p.original(data))
    assert len(lines)==len(docs)==100
    tagged = []
    for j,(text,line) in enumerate(zip(docs,lines)):
        i,*ns = map(int,line.split())
        assert i==j
        # Include coordinated and elliptical literals. Five explicit
        # extra kick descriptions; exclude non-kicks such as TD passes.
        pattern = rb"\b\d{2}(?=(?:(?:-yard|-)?(?:, \d{2})?,? and (?:a )?\d{2})?[- ]yard field goal\b)"
        offsets = [m.start() for m in re.finditer(pattern,text.encode(),re.I)]
        for piece in {28:["52-yarder","46-yarder"],40:["50-yard attempt"],
                      58:["36 yarder"],82:["50-yard FG"]}.get(j,[]):
            assert text.count(piece)==1
            offsets.append(text.encode().index(piece.encode()))
        offsets.sort()
        digits = [int(text.encode()[k:k+2]) for k in offsets]
        assert digits==list(map(abs,ns)),(j,ns,digits)
        tagged.append(" ".join([str(i),*(f"{a}:{n}" for a,n in zip(offsets,ns))]))
    return ("\n".join(tagged)+"\n").encode()


if __name__=="__main__":
    assert __debug__ and v.r.sha(v.OUT/"implementation.json")==LOCK
    source = Path(sys.argv[1])
    assert v.r.load(v.OUT/"reserve.json")==v.h.manifest(source)
    raw = positions(v.h.select(source))
    file = HERE/"replication.txt"
    if not file.exists():
        with file.open("xb") as f:
            f.write(raw)
    assert file.read_bytes()==raw
    print(v.r.digest(raw))
