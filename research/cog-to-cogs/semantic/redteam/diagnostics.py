"""Post-collection comparisons. Never change the grades or the raw records."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import reconcile_red as a

w,v,s,c=a.w,a.v,a.s,a.c


def distinctions(groups,records):
    """Compare typed rows, evidence after the header and actual decisions."""
    by_label={w.label(g):g for g in groups}
    stats={}
    for family in c.FAMILIES:
        labels=[family+mode+"-1" for mode in ("record","game")]
        left,right=[by_label[k] for k in labels]
        for field in ("writes","queries"):
            for x,y in zip(left[field],right[field]):
                assert x["wire"]==dict(y["wire"],op=x["wire"]["op"])
                assert x.get("want")==y.get("want")
        for key in labels:
            rec=records[key]
            counts=Counter()
            stats[key]=counts
            for i in range(0,100,2):
                d,e=rec["loaded"][i:i+2]
                assert d["source"]!=e["source"]
                counts["pairs"]+=1
                counts["same_rows"]+=d["rows"]==e["rows"]
                counts["same_after_header"]+=d["rows"][1:]==e["rows"][1:]
                def calls(j):
                    return {(x["op"],x["status"]=="fresh"):
                            (x["decision"],x["reason"],x["value"],x["answer"],
                             x["status"],x["basis"][2:]) for x in rec["answers"][6*j:6*j+6]}
                first,second=calls(i),calls(i+1)
                assert len(first)==len(second)==6
                counts["same_six"]+=first==second
    return stats


def account(groups,records):
    answers=Counter()
    for g in groups:
        rec=records[w.label(g)]
        answers["accepted_writes"]+=sum("error" not in row for row in rec["writes"])
        answers["rejected_writes"]+=sum("error" in row for row in rec["writes"])+len(rec["rejected"])
        answers["saved"]+=sum("claim" in d for d in rec["loaded"])
        for i,row in enumerate(rec["answers"]):
            answers["queries"]+=1
            if "prior" in row:
                answers["reviews"]+=1
                answers["matching"]+=s.matching(v.plain(row),v.plain(rec["answers"][i^1]))
    return answers


def examples(groups,records):
    """Representative controlled cases, plus every prose result without the corpus."""
    for g in groups:
        key=w.label(g)
        rec=records[key]
        name=g["name"]
        if name=="prose":
            for i,d in enumerate(rec["loaded"]):
                responses=[]
                for j in range(3*i,3*i+3):
                    x=g["queries"][j]
                    raw=v.plain(rec["answers"][j])
                    grade,flags=s.check(x,raw,d)
                    responses.append(dict(op=x["want"]["op"],expected=x["want"]["value"],
                                          blocker=x["want"]["reason"],offsets=x["offsets"],
                                          observed=raw,grade=grade,flags=flags))
                yield dict(phase=key,document=d,category=x["category"],responses=responses)
            continue
        if name in ("room","retry","full","limit"):
            continue
        books={"g0","g1","b0","b1","positive0","title0","sentence0"}
        documents=[dict(request=x["wire"],loaded=d) for x,d in zip(g["writes"],rec["loaded"])
                   if x["wire"]["id"] in books]
        responses=[dict(request=x["wire"],expected=x["want"],observed=v.plain(row))
                   for x,row in zip(g["queries"],rec["answers"]) if x["book"] in books]
        assert documents and responses
        yield dict(phase=key,documents=documents,responses=responses)
