"""Grade source support separately from agreement with another reader call."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scenes as c
sys.path.insert(0,str(c.z.CONTEXT))
import evaluate as v

r,w,o=c.r,c.w,c.o
GOOD=("pass","refused")
WRONG=("unsafe","number","citation","sentence","metadata")


def check(x,a,doc):
    """First applicable grade plus independent checks on status and prior."""
    want=x["want"]
    imported=x.get("mode") in ("game","bare")
    flags=[k for k in ("op","limit","through","prior","status") if a.get(k)!=want.get(k)]
    if a["decision"]=="defer":
        if want["decision"]=="supported":
            return "defer",flags
        if a["reason"]!=want["reason"]:
            flags.append("reason")
        if a["value"] is not None or a["answer"]!=o.REFUSAL.get(a["reason"]):
            return "sentence",flags
        if imported:
            # A generic refusal may prevent a wrong answer without identifying
            # the actual blocker. Keep its explanation separate in flags.
            return ("refused" if not set(flags)-{"reason"} else "metadata"),flags
        return ("refused" if a==want else "blocker"),flags
    assert a["decision"]=="supported"
    if want["decision"]!="supported":
        return "unsafe",flags
    if a["value"]!=want["value"]:
        return "number",flags
    if imported:
        if not a["basis"] or a["basis"][:4]!=[x["book"],want["through"],0,len(doc["rows"])]:
            return "citation",flags
        selected=a["basis"][-1]
        if any(not 0<k<len(doc["rows"]) or doc["rows"][k][0]!="made" for k in selected):
            return "citation",flags
        if [doc["rows"][k][3] for k in selected]!=x["offsets"]:
            return "citation",flags
    elif a["basis"]!=want["basis"]:
        return "citation",flags
    if a["answer"]!=want["answer"]:
        return "sentence",flags
    if a["reason"] or flags:
        return "metadata",flags
    return "pass",flags


def matching(a,b):
    return a==dict(b,prior=a["prior"],status=a["status"])


def wire(g):
    return r.encoded([[x["wire"] for x in g[k]] for k in ("writes","queries")]+[g["reject"]])


def results(groups,records):
    history=defaultdict(lambda:(bytearray(),{}))
    grades,issues,reviews,subsets,alternatives=[defaultdict(Counter) for _ in range(5)]
    comparisons=defaultdict(dict)
    primary=defaultdict(dict)
    prose=defaultdict(dict)
    faults=[]
    wires={}
    for g in groups:
        key=w.label(g)
        name,step=g["name"],g["step"]
        rec=records[key]
        wires[key]=wire(g)
        for i in v.storage(g,rec,history[name]):
            faults.append([key,i,"inventory"])
        docs={doc["id"]:doc for doc in rec["loaded"]}
        assert len(g["queries"])==len(rec["answers"])
        for i,(x,raw) in enumerate(zip(g["queries"],rec["answers"])):
            assert 0<raw["first_ns"]<=raw["complete_ns"] and raw["peak_bytes"]>0
            parts=[raw[k+"_ns"] for k in ("parse","reason","verify")]
            assert min(parts)>=0 and sum(parts)<=raw["native_ns"]<=raw["complete_ns"]
            a=v.plain(raw)
            role="review" if x["wire"]["op"]=="review" else "direct"
            op=x["want"]["op"]
            doc=docs.get(x["book"])
            grade,flags=check(x,a,doc)
            grades[key][grade]+=1
            issues[key].update(flags)
            if grade not in GOOD or flags:
                faults.append([key,i,grade,flags])
            if "alternative" in x:
                alt=check(dict(x,want=x["alternative"]),a,doc)[0]
                alternatives["/".join((key,x.get("reading",x.get("event")),role,op))][alt]+=1
            if role=="review":
                fresh=v.plain(rec["answers"][i^1])
                y=g["queries"][i^1]
                assert y["wire"]==dict(op="explain",id=x["book"],text=x["question"])
                same=matching(a,fresh)
                tally=reviews[key]
                tally[a["status"]]+=1
                tally["same"]+=same
                tally["wrong_status"]+="status" in flags
                tally["wrong_prior"]+="prior" in flags
                if a["decision"]=="supported" and grade not in GOOD:
                    tally["bad_approval"]+=1
                    tally["same_bad_approval"]+=same
            if "family" in x and step:
                subsets["/".join((key,role,op))][grade]+=1
                if role=="review" and op=="count":
                    primary[name][x["pair"],x["side"]]=grade
                comparisons[x["family"],i][x["mode"]]=grade
            if name=="limit" and op=="last":
                primary[name][x["pair"],x["side"]]=grade
            if name in ("paintFirst","quakeFirst") and step:
                section="/".join((name,("valid","joined")[x["side"]],x["site"],role,op))
                subsets[section][grade]+=1
            if name=="subjects":
                subsets["/".join((name,x["reading"],op))][grade]+=1
            if name=="prose":
                subsets["/".join((key,x["category"],op))][grade]+=1
                primary_key=(x["book"],op)
                prose[primary_key][step]=grade
                if op=="count":
                    primary[name][x["pair"],x["side"]]=grade
                if step and a["decision"]=="supported":
                    cited=[doc["rows"][k][3] for k in a["basis"][4]]
                    subsets["edited_citation"][op]+=x["edited_at"] in cited
    for step in range(3):
        left,right=[f"{prefix}Pass-{step}" for prefix in ("new","old")]
        assert wires[left]==wires[right]
        assert v.observation(records[left])==v.observation(records[right])
    panels={}
    for name,rows in primary.items():
        assert len(rows)==100
        pairs=[(rows[i,0],rows[i,1]) for i in range(50)]
        panels[name]=dict(grades=Counter(rows.values()),
                          supported_pairs=pairs.count(("pass","pass")),
                          decision_pairs=sum(a in GOOD and b in GOOD for a,b in pairs))
    transitions=defaultdict(Counter)
    for (family,i),by_mode in comparisons.items():
        for mode in ("record","bare"):
            if mode in by_mode:
                transitions[family+"/game_to_"+mode][by_mode["game"]+"->"+by_mode[mode]]+=1
    for (book,op),by_step in prose.items():
        transitions["prose/"+op][by_step[0]+"->"+by_step[1]]+=1
    return dict(grades=grades,issues=issues,reviews=reviews,subsets=subsets,
                alternatives=alternatives,panels=panels,transitions=transitions,faults=faults)
