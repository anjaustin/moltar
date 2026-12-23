"""Reference answers from annotated scenes, independent of native predictions."""
from itertools import product

OPS = ("min","max","first","last","count","sum","range")
QUESTIONS = dict(zip(OPS,[
    *[f"How many yards was the {a} field goal?" for a in ("shortest","longest","first","last")],
    "How many field goals were made?",
    "How many total yards of field goals were made in the game?",
    "How many yards longer was the longest field goal than the shortest?",
]))
QUESTIONS.update(inspection="Did the last inspection pass?", clearance="Is there current clearance?")
REFUSAL = {
    "open":"The record does not cover the entire game.",
    "choose_game":"Which game do you mean?",
    "pending":"An unresolved ruling could change the answer or its evidence.",
    "reinspect":"Clearance needs a new inspection after the earthquake.",
    "unreadable":"I cannot establish that from the updated record.",
    "no_score":"There is no made field goal to measure.",
    "absent":"I need more information.",
}


def prompt(op,scope=""):
    if isinstance(op,int):
        q = "Were any field goals made?" if op==1 else f"Were at least {op} field goals made?"
    else:
        q = QUESTIONS[op]
    return f"{scope}: {q}" if scope else q


def render(op,v):
    if op=="at_least":
        return "Yes." if v else "No."
    if op=="clearance":
        return "The register shows current clearance." if v else "The register denies clearance."
    if op=="inspection":
        return "The last inspection passed." if v else "The last inspection failed."
    if op=="count":
        return f"{v} field goal"+(" was" if v==1 else "s were")+" made."
    unit = "yard" if v==1 else "yards"
    if op=="sum":
        return f"The made field goals totaled {v} {unit}."
    if op=="range":
        return f"The difference was {v} {unit}."
    adj = {"min":"shortest","max":"longest"}.get(op,op)
    return f"The {adj} field goal was {v} {unit}."


def numeric(op,events):
    """An event is (primary row or byte position, yards)."""
    ids = [j for j,v in events]
    vals = [v for j,v in events]
    if op=="count":
        return len(vals),ids
    if not vals:
        return None,[]
    if op in ("first","last"):
        j,v = events[0 if op=="first" else -1]
        return v,[j]
    if op in ("min","max"):
        v = (min if op=="min" else max)(vals)
        return v,[j for j,x in events if x==v]
    assert op in ("sum","range")
    return (sum(vals) if op=="sum" else max(vals)-min(vals)),ids


def worlds(rows):
    ruled = {a[5]:a[0] for a in rows if a[0] in ("counts","void","pending")}
    optional = [j for j,k in ruled.items() if k=="pending"]
    for flags in product((False,True), repeat=len(optional)):
        include = dict(zip(optional,flags))
        yield [(j,a[-1]) for j,a in enumerate(rows) if a[0]=="made" and
               ruled.get(j)!="void" and include.get(j,True)]


def sufficient(rows,op):
    possible = list(worlds(rows))
    closed = rows[0][0]=="closed"
    if isinstance(op,int):
        shared = set.intersection(*(set(xs) for xs in possible))
        if len(shared)>=op:
            return 1,[j for j,_ in sorted(shared)[:op]],""
        if not closed:
            return None,[],"open"
        if all(len(xs)<op for xs in possible):
            return 0,[],""
        return None,[],"pending"
    if not closed:
        return None,[],"open"
    answers = [numeric(op,xs) for xs in possible]
    if any(a!=answers[0] for a in answers):
        return None,[],"pending"
    val,support = answers[0]
    return val,support,"no_score" if val is None else ""


def expected(op,through,basis=None,value=None,reason="",prior=None):
    assert (value is None)==bool(reason)
    limit = op if isinstance(op,int) else 0
    name = "at_least" if limit else op
    answer = REFUSAL[reason] if reason else render(name,value)
    rec = dict(answer=answer,decision="defer" if reason else "supported",reason=reason,
               op=name,limit=limit,value=value,through=through,basis=basis,status="fresh")
    if prior:
        rec["prior"] = receipt(prior)
        if reason:
            rec["status"] = "suspended"
        elif prior["basis"]==basis:
            rec["status"] = "retained"
        else:
            rec["status"] = "renewed" if prior["value"]==value else "changed"
    return rec


def receipt(rec):
    assert rec["decision"]=="supported"
    return {k:rec[k] for k in ("through","op","limit","value","basis")}


def game(book,revision,log,op,offset=0,through=None,prior=None):
    if log.rows[0][0]=="bad_game":
        v,selected,why = None,[],"unreadable"
    else:
        v,selected,why = sufficient(log.rows,op)
    basis = [book,revision,offset,offset+len(log.rows),[offset+i for i in selected]]
    return expected(op,through or revision,basis,v,why,prior)
