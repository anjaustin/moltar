"""Can a fixed answer per visible input satisfy all supplied reference labels?

Post-collection audit. Input identity excludes the example ID and labels.
Keep the no-answer outcome distinct from every text, including text that
normalizes to an empty string. Never drop, relabel or change the scorer.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clauses
import prose


def capacity(choices,normalize=False):
    """One vote per row for each distinct outcome that would pass it."""
    votes = Counter()
    for answers in choices:
        if answers:
            votes.update({clauses.normalized(s) if normalize else s for s in answers})
        else:
            votes[None] += 1
    return max(votes.values())


def batch_line(row):
    # Training was used by the Python extractors, never by the batch
    # reader. Count oversize lines without dropping them from the audit.
    _,q,p,_ = row
    line = ("%s\t%s\n" % tuple(s.translate(str.maketrans("\t\r\n","   ")) for s in (q,p))).encode()
    assert b"\0" not in line
    if len(line)<8192:
        assert line==next(prose.inputs([row]))
    return line


def duplicates(rows):
    groups = defaultdict(list)
    visible = {}
    for row in rows:
        line = batch_line(row)
        i,q,p,answers = row
        # The C batch format replaces tabs and newlines. Check whether it
        # merges any previously different inputs in these two splits.
        assert visible.setdefault(line,(q,p))==(q,p)
        groups[q,p].append((i,answers))
    assert len(rows)==len(set(x[0] for x in rows))==sum(map(len,groups.values()))
    for (q,p),items in groups.items():
        if len(items)==1:
            continue
        answers = [x[1] for x in items]
        yield dict(question=sha256(q.encode()).hexdigest(),paragraph=sha256(p.encode()).hexdigest(),
                   ids=sorted(i for i,_ in items),answerable=sum(map(bool,answers)),
                   exact=capacity(answers),normalized=capacity(answers,True))


def audit(path,digest):
    assert prose.digest(path)==digest
    rows = list(prose.cases(prose.load(path)))
    groups = list(duplicates(rows))
    assert all(len(g["ids"])==2 for g in groups)
    result = dict(records=len(rows),distinct=len(rows)-len(groups),
                  mixed=sum(g["answerable"]==1 for g in groups),
                  over_chunk=sum(len(p.encode())>1600 for _,_,p,_ in rows),
                  over_batch=sum(len(batch_line(r))>=8192 for r in rows))
    for k in ("exact","normalized"):
        result[k] = len(rows)-sum(len(g["ids"])-g[k] for g in groups)
    print(path.name,result)
    return dict(dataset=digest,summary=result,duplicates=groups)


if __name__=="__main__":
    assert __debug__
    action,dev,train = sys.argv[1:]
    output = [audit(Path(dev),prose.DATA),audit(Path(train),clauses.TRAIN)]
    encoded = b"".join((json.dumps(x,sort_keys=True,separators=(",",":"))+"\n").encode() for x in output)
    path = HERE/"consistency.jsonl"
    if action=="record":
        with path.open("xb") as dst:
            dst.write(encoded)
    else:
        assert action=="check"
    assert path.read_bytes()==encoded
    print(prose.digest(path))
