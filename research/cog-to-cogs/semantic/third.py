"""Bind the third event transcription to DROP. No predictions or labels."""
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import reconcile as a

LOCK = "6a5ccdef3520ec5cf8298bb0eb603394fdd94dd6a60469ed1b1ed7b559730e9d"


def rows(path):
    assert a.r.sha(a.OUT/"implementation.json")==LOCK
    assert a.r.sha(a.OUT/"reserve.json")==a.RESERVE
    assert a.r.load(a.OUT/"reserve.json")==a.boundary.manifest(path)
    data = a.boundary.select(path)
    signed = (HERE/"third.txt").read_text().splitlines()
    assert len(signed)==100
    out = []
    for j,(key,text,qa) in enumerate(data["train"]+data["dev"]):
        index,*values = map(int,signed[j].split())
        assert index==j
        raw = text.encode()
        pattern = rb"\b\d{2}(?=(?:(?:-yard)?(?:, \d{2})? (?:and|then) (?:a )?\d{2})?[- ]yard(?: field[ -]goal\b|er\b))"
        offsets = [m.start() for m in re.finditer(pattern, raw, re.I)]
        assert [int(raw[i:i+2]) for i in offsets]==list(map(abs,values)),(j,values,offsets)
        op = a.v.direct(qa)
        events = list(zip(offsets,values))
        changed,other = a.v.replace(text,events,op)
        delta = [i for i in range(len(events)) if events[i]!=other[i]]
        assert len(delta)==1 and other[delta[0]][1]==a.v.value(other,op)
        assert events[delta[0]][1]!=a.v.value(events,op)
        table = list(re.finditer(rb"\b(\d{2})(?:-yard| yd) FG\b",raw))
        if j in (36,56,90):
            assert [int(m[1]) for m in table]==values
            start = table[delta[0]].start()
            buf = changed.encode()
            changed = (buf[:start]+str(other[delta[0]][1]).encode()+buf[start+2:]).decode()
        else:
            assert not table
        out.append((key,qa,op,[(text,events),(changed,other)]))
    return out


if __name__=="__main__":
    assert __debug__
    cases=rows(Path(sys.argv[1]))
    print(len(cases),sum(len(x[3][0][1]) for x in cases),
          sum(x[2]=="max" for x in cases),a.r.digest(a.r.encoded(cases)))
