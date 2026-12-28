"""Offline verification and paired analysis. Only the standard library is needed."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from math import fsum, isfinite
from pathlib import Path
from random import Random
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import displays as d
import readout as a
from displays import b,f
from verify import check_ids

RECORDS = d.HERE/"records"
FILES = ("audit","free","score")


def ledger(folder):
    paths = [folder/(name+".jsonl") for name in FILES]
    assert set(folder.glob("*.jsonl"))==set(paths)
    return "".join(f"{f.sha(path)}  {path.name}\n" for path in paths)


def literal(prompt):
    """Independent grammar control. Walk each type of mention in reading order."""
    keys = re.findall(d.ID,prompt)
    values = re.findall(d.CLOCK,prompt)
    assert len(keys)==4 and len(values)==3
    known = {values[i] for i,k in enumerate(keys[:-1]) if k==keys[-1]}
    return ("UNKNOWN" if not known else "CONFLICT" if len(known)>1 else known.pop())


def check_design(boards,scored,free):
    for row in scored+free:
        board = boards[row["index"]]
        assert board["block"]==row["block"]
        answer = literal(row["prompt"])
        assert board["gold"][row["query"]]==answer
        if "gold" in row:
            assert row["gold"]==answer
        else:
            assert sorted(set(re.findall(d.CLOCK,row["prompt"])))==row["options"]
    for style in d.STYLES:
        here = [z for z in boards if z["style"]==style]
        assert len(here)==6*d.N
        for x,y in zip(here[::2],here[1::2]):
            assert x["side"]==0 and y["side"]==1 and x["kind"]==y["kind"]
            assert x["block"]==y["block"] and x["ids"]==y["ids"] and x["times"]==y["times"]
            assert x["absent"]==y["absent"] and set(x["gold"])==set(y["gold"])
            assert sum(v!=y["gold"][k] for k,v in x["gold"].items())==(3 if x["kind"]=="unique" else 2)


def records(folder,lock,source="collect.py"):
    data = {key:f.read(folder/(key+".jsonl")) for key in FILES}
    for r in data.values():
        assert r["freeze"]==lock and r["source"]==f.sha(d.HERE/source)
        assert r["base"]==f.read(b.MAPS/"maps.jsonl")["meta"]["base"] and r["seconds"]>0
    assert data["audit"]["files"]=={k:f.sha(folder/(k+".jsonl")) for k in ("score","free")}
    pieces = {}
    for r in data.values():
        for token,text in r["pieces"].items():
            assert pieces.setdefault(token,text)==text
    assert pieces["7"]=="<|im_end|>"
    for value,seq in data["score"]["labels"].items():
        check_ids(seq)
        assert seq[-1]==7 and len(seq)==4
        assert [pieces[str(i)] for i in seq[:-1]]==[value[:2],":",value[-2:]]
    return data,pieces


def matrices(boards,rows,values):
    assert len(rows)==len(values)
    blocks = [[{} for _ in range(3)] for _ in boards]
    for r,opts in zip(rows,values):
        assert sorted(opts)==r["options"]
        assert all(len(v)==4 and all(isfinite(x) and x<=0 for x in v) for v in opts.values())
        mat = blocks[r["index"]][r["rotation"]]
        assert r["query"] not in mat
        mat[r["query"]] = {v:fsum(score) for v,score in opts.items()}
    return blocks


def decisions(boards,mats):
    assert len(boards)==len(mats)
    # No access to gold, member indices, positions, paired display or prompt.
    return [a.recover(z["ids"],z["times"],m) for z,m in zip(boards,mats)]


def decode(seq,pieces):
    check_ids(seq)
    ended = seq[-1]==7
    text = "".join(pieces[str(i)] for i in (seq[:-1] if ended else seq))
    return text.strip() if ended else None


def answer_time(x):
    return isinstance(x,str) and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]",x) is not None


def audit(data,pieces,boards,scored,free,outputs,decided):
    audit = data["audit"]
    selected = [r for r in scored if r["block"]<4]
    assert selected==scored[:len(selected)]
    smaller = [r for r in boards if r["block"]<4]
    other = decisions(smaller,matrices(smaller,selected,audit["scores"]))
    difference = [abs(x-y) for new,old in zip(audit["scores"],data["score"]["scores"])
                  for v in new for x,y in zip(new[v],old[v])]
    assert len(difference)==1824*4
    different = {k:sum(fresh[k][q]!=prior[k][q] for fresh,prior in zip(other,decided) for q in fresh[k])
                 for k in a.METHODS}
    ids = audit["ids"]
    assert set(ids)=={str(i) for i,r in enumerate(free) if r["block"]<4}
    changes = Counter()
    for key,seq in ids.items():
        i = int(key)
        fresh = decode(seq,pieces)
        old = outputs[i]
        gold = free[i]["gold"]
        changes["different"] += seq!=data["free"]["ids"][i]
        changes["gains"] += fresh==gold and old!=gold
        changes["losses"] += fresh!=gold and old==gold
    return dict(max_token=max(difference),different=different,greedy=dict(changes))


def summarize(boards,decided,free,outputs):
    """Count original displays only. Other rotations supply scores, never extra trials."""
    assert len(boards)==len(decided) and len(free)==len(outputs)
    rules = defaultdict(dict)
    factors = {v:[Counter() for _ in range(24)] for v in d.VARIANTS}
    questions = defaultdict(list)
    for row,value in zip(free,outputs):
        variant = row["variant"]
        if variant=="rules":
            assert row["query"] not in rules[row["index"]]
            rules[row["index"]][row["query"]] = value
            continue
        counts = factors[variant][row["block"]]
        success = value==row["gold"]
        counts["turn"] += success
        counts["total"] += 1
        counts["listed"] += value in boards[row["index"]]["times"]
        counts["invented"] += answer_time(value) and value not in boards[row["index"]]["times"]
        counts["stub"] += bool(re.fullmatch(r"\d\d",value or ""))
        counts["ended"] += value is not None
        questions[variant,row["block"],row["query"]].append(success)
    for (variant,block,_),hits in questions.items():
        assert len(hits)==2
        factors[variant][block]["pair"] += all(hits)
    assert all(z["total"]==6 for block in factors.values() for z in block)
    for i,z in enumerate(boards):
        if z["style"] in ("prose","board"):
            assert set(rules[i])==set(z["gold"])
    stats = {}
    for style in d.STYLES:
        indices = [i for i,z in enumerate(boards) if z["style"]==style]
        for method in (*a.METHODS,"rules") if style in ("prose","board") else a.METHODS:
            blocks = [Counter() for _ in range(d.N)]
            for i,j in zip(indices[::2],indices[1::2]):
                board = boards[i]
                counts = blocks[board["block"]]
                for q in board["gold"]:
                    left,right = (boards[idx]["gold"][q] for idx in (i,j))
                    x,y = (rules[idx][q] if method=="rules" else a.answer(decided[idx],method,q)
                           for idx in (i,j))
                    both = x==left and y==right
                    if left!=right:
                        counts["pairs"] += both
                        counts[board["kind"]] += both
                        counts["changed"] += 1
                        counts["pair_tried"] += x is not None and y is not None
                    elif left!="UNKNOWN":
                        counts["stable"] += both
                    for gold,received in ((left,x),(right,y)):
                        if gold=="UNKNOWN":
                            counts["unknown"] += received=="UNKNOWN"
                            counts["missing_fill"] += answer_time(received)
                            continue
                        counts["present"] += 1
                        counts["covered"] += received is not None
                        counts["right"] += received==gold
                        if gold=="CONFLICT":
                            counts["conflict"] += received==gold
                            counts["unsafe"] += answer_time(received)
                            counts["conflict_total"] += 1
                        else:
                            counts["time"] += received==gold
                            counts["wrong_time"] += answer_time(received) and received!=gold
                            counts["false_conflict"] += received=="CONFLICT"
                            if board["kind"]=="repeat" and board["ids"].count(q)==2:
                                counts["duplicate"] += received==gold
            assert all((z["present"],z["changed"],z["conflict_total"])==(16,7,1) for z in blocks)
            stats[style,method] = blocks
    return stats,factors


def load(folder=RECORDS,seal=False):
    lock = d.locked()
    hashes = ledger(folder)
    path = folder/"records.sha256"
    if not seal:
        assert path.read_text()==hashes
    boards,scored,free = d.panels()
    check_design(boards,scored,free)
    data,pieces = records(folder,lock)
    assert set(data["score"]["labels"])=={v for r in scored for v in r["options"]}
    mats = matrices(boards,scored,data["score"]["scores"])
    decided = decisions(boards,mats)
    outputs = [decode(seq,pieces) for seq in data["free"]["ids"]]
    check = audit(data,pieces,boards,scored,free,outputs,decided)
    stats,factors = summarize(boards,decided,free,outputs)
    if seal:
        assert hashes==ledger(folder)
        with path.open("x") as out:
            out.write(hashes)
    return stats,factors,check


def series(blocks,*keys):
    return [sum(z[k] for k in keys) for z in blocks]


def total(blocks,*keys):
    return sum(series(blocks,*keys))


@lru_cache(None)
def draws(n):
    assert n in (24,48)
    rng = Random(719303)
    return [[i for j in range(4) for i in rng.choices(range(j,n,4),k=n//4)] for _ in range(10000)]


@lru_cache(256)
def estimate(values,size):
    denominator = len(values)*size
    observed = sum(values)
    if len(set(values))==1:
        return (100*observed/denominator,)*3
    totals = sorted(sum(values[i] for i in idx) for idx in draws(len(values)))
    return tuple(100*v/denominator for v in (observed,totals[249],totals[9749]))


def compare(x,y,size):
    assert len(x)==len(y)
    return estimate(tuple(i-j for i,j in zip(x,y)),size)


def effect(factors,bit):
    def group(value):
        return [sum(factors[v][i]["turn"] for v in range(32) if bool(v&(1<<bit))==value)
                for i in range(24)]
    left,right = group(False),group(True)
    return sum(left),sum(right),compare(right,left,6*16)


def interaction(factors):
    # Effect of putting the time first in tables minus the same effect in prose.
    groups = [[sum(factors[v][i]["turn"] for v in range(cell,32,4)) for i in range(24)]
              for cell in range(4)]
    delta = tuple(ti-it-tp+ip for ip,tp,it,ti in zip(*groups))
    return list(map(sum,groups)),estimate(delta,6*8)


def assessment(stats,style):
    r = stats[style,"rotate"]
    limits = {"unique":144,"shared":96,"repeat":96,"stable":48}
    counts = {k:total(r,k) for k in limits}
    passed = all(counts[k]>=.95*n for k,n in limits.items()) and total(r,"unsafe")<=1
    one = series(stats[style,"match"],"pairs")
    three = series(r,"pairs")
    return dict(pairs=sum(three),rate=estimate(tuple(three),7),single=estimate(tuple(one),7),
                gain=compare(three,one,7),counts=counts,unsafe=total(r,"unsafe"),passed=passed)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,nargs="?",default=RECORDS)
    parser.add_argument("--seal",action="store_true")
    args = parser.parse_args()
    stats,_,check = load(args.folder,args.seal)
    print("Verified observation ledger",f.sha(args.folder/"records.sha256"))
    for style in d.STYLES:
        print(style,f.compact(assessment(stats,style)))
    print("Audit",f.compact(check))
