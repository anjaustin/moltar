"""Exploratory alternative on the exposed SQuAD paragraphs, outside chat.

RAW: the frozen reader deferred on every example. NODES: separate word
order from subject, predicate, answer span and polarity. REFLECT: could
an exact declarative sentence with a single gap replace topic-specific
grammars? SYNTHESIZE: invert interrogatives, keep all words of the
predicate, require an explicit answer at the gap and a single candidate.
Score every question, including those labelled impossible. Treat any
non-reference answer as a failure of the proposed exact-answer contract.
This doesn't decide semantic equivalence. Never deliver this hypothesis.
"""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import prose

NAME = r"[A-Z][\w'-]*(?: (?:[A-Z][\w'-]*|of|the|and|de)){0,6}"
YEAR = r"[12][0-9]{3}"
DATE = rf"(?:(?:[A-Z][a-z]+ )?[0-9]{{1,2}},? (?:[A-Z][a-z]+ )?|[A-Z][a-z]+ )?{YEAR}"
PHRASE = r"[\w'-]+(?: [\w'-]+){0,9}"
STOP = re.compile(r"\b(?:not|no|never|neither|except|only|formerly|claimed|alleged|incorrect|thought|"
                  r"proposed|according|if|possibly|may|might|could|would|but|reportedly)\b",re.I)


def patterns(q):
    if not q.endswith("?") or STOP.search(q):
        return
    words = q[:-1].split()
    if len(words)<4:
        return
    what,aux,*rest = words
    def exact(part):
        return "(?i:"+re.escape(" ".join(part))+")"
    if what in ("Who","What","Which"):
        # The subject itself is missing.
        if what!="Which":
            yield "subject",rf"({NAME}) "+exact(words[1:])
        if aux in ("was","is","were","are"):
            yield "definition",exact(rest+[aux])+rf" ({NAME if what=='Who' else PHRASE})"
    if what=="When" or words[:3] in (["In","what","year"],["In","which","year"]):
        predicate = words[1:] if what=="When" else words[3:]
        if predicate and predicate[0] in ("was","is","were","are"):
            for i in range(2,len(predicate)):
                yield "time",exact(predicate[1:i]+predicate[:1]+predicate[i:])+rf" (?:in|on) ({DATE})"
    if what=="Where" and aux in ("was","is","were","are"):
        for i in range(1,len(rest)+1):
            yield "place",exact(rest[:i]+[aux]+rest[i:])+rf" (?:in|at|on) ({NAME})"
    if words[:2]==["How","many"]:
        yield "number",rf"([0-9]+(?:,[0-9]{{3}})*) "+exact(rest)
    if what=="Who" and aux=="did" and len(rest)>=2:
        yield "object",exact(rest[:-1]+[rest[-1]+"ed"])+rf" ({NAME})"


def extract(q,p):
    spans = {}
    # Whole sentences only. A comma may introduce a restriction or attribution.
    for rule,pattern in patterns(q):
        for m in re.finditer(r"(?:\A|(?<=[.!?]) )"+pattern+r"(?=[.!?](?: |$))",p):
            if not STOP.search(m[0]):
                spans[m[1]] = (rule,m.start(1),m.end(1))
    if len(spans)==1:
        return next(iter(spans.values()))


def experiment(rows):
    result = []
    for i,q,p,answers in rows:
        v = extract(q,p)
        if v:
            rule,start,end = v
            status = "exact" if p[start:end] in answers else "miss" if answers else "false approval"
            result.append(dict(id=i,rule=rule,start=start,end=end,status=status))
    return result


if __name__ == "__main__":
    assert __debug__
    action,directory,dataset = sys.argv[1:]
    raw,source = Path(directory),Path(dataset)
    assert prose.digest(source)==prose.DATA
    rows = list(prose.cases(prose.load(source)))
    meta = dict(program=prose.digest(Path(__file__)),loader=prose.digest(HERE/"prose.py"),dataset=prose.DATA,rows=len(rows))
    if action=="run":
        raw.mkdir()
        prose.save(raw/"freeze.json",dict(meta,utc=datetime.now(timezone.utc).isoformat()))
        prose.save(raw/"spans.json",experiment(rows))
        prose.save(raw/"records.lock",{p.name:prose.digest(p) for p in raw.iterdir()})
    else:
        assert action=="check"
    f = prose.load(raw/"freeze.json")
    assert f == dict(meta,utc=f["utc"])
    assert prose.load(raw/"records.lock") == {p.name:prose.digest(p) for p in raw.iterdir() if p.name!="records.lock"}
    result = prose.load(raw/"spans.json")
    assert result == experiment(rows)
    print(len(result),Counter((x["rule"],x["status"]) for x in result),prose.digest(raw/"records.lock"))
