"""Paired displays with identical inventories, including repeats and true conflicts."""
from pathlib import Path
from random import Random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"selection"))
import boards as b
from boards import f

N = 48
STYLES = ("prose", "board", "messages", "similar")
KINDS = ("unique", "shared", "repeat")
BITS = ("time first", "table", "route noun", "long question", "long instruction")
EXTRA = ("no header", "flat rows", "no pipe", "prose lines", "prose header")
VARIANTS = (*range(32), *EXTRA)
ID = r"\b\d{3,4}\b"
CLOCK = r"\b\d\d:\d\d\b"
PARENT = b.HERE/"records"


def inventory(body):
    """Two independent bags. Discard both original positions and line numbers."""
    names = sorted(re.findall(ID, body))
    times = sorted(re.findall(CLOCK, body))
    assert len(names) == len(times) == 3
    return names, times


def render(entries, variant):
    if variant == "messages":
        text = " ".join(f"The {bus} is due out at {time}." for bus,time in entries)
        return "Dispatch log: "+text, "What departure was reported for service {}? Give just the time (HH:MM)."
    v = {"prose":0, "board":31, "similar":31, "prose lines":0, "prose header":0,
         "no header":31, "flat rows":31, "no pipe":31}.get(variant,variant)
    noun = "route" if v&4 else "bus"
    lines = []
    for bus,time in entries:
        if v&2:
            parts = [f"{noun.title()} {bus}", time]
            lines.append((" " if variant == "no pipe" else " | ").join(parts[::-1] if v&1 else parts))
        else:
            lines.append(f"At {time}, {noun} {bus} leaves." if v&1 else f"{noun.title()} {bus} leaves at {time}.")
    header = (v&2 and variant != "no header") or variant == "prose header"
    sep = "\n" if (v&2 and variant != "flat rows") or variant == "prose lines" else " "
    body = ("Departure board:\n" if header else "") + sep.join(lines)
    question = (f"At what time does {noun} {{}} depart?" if v&8 else f"When does {noun} {{}} leave?")
    instruction = ("Respond with the time alone in HH:MM format." if v&16 else "Answer only HH:MM.")
    return body, question+" "+instruction


def ask(entries, variant, query, rules=False):
    body, instruction = render(entries,variant)
    prompt = body + ("\n" if "\n" in body and variant != "prose header" else " ") + instruction.format(query)
    if rules:
        prompt += (" If the requested service is absent, answer UNKNOWN instead. "
                   "If it has two different times, answer CONFLICT instead.")
    return prompt


def truth(entries, query):
    values = {v for u,v in entries if u == query}
    if not values:
        return "UNKNOWN"
    return values.pop() if len(values)==1 else "CONFLICT"


def blocks():
    rng = Random(902451)
    used = {int(x) for rows in b.panels().values() for r in rows for x in re.findall(ID,r["prompt"])}
    used.update(r["key"] for split in f.panels().values() for rows in split.values() for r in rows)
    pool = [str(n) for n in range(100,1000) if n not in used]
    assert len(pool)==240
    rng.shuffle(pool)
    seen = set()
    rounded = [(h,m) for h in range(24) for m in (0,30)]
    rng.shuffle(rounded)
    result = []
    for j in range(N):
        names = [pool.pop() for _ in range(4)]
        prefix = pool.pop()
        aliases = [prefix+str(k) for k in rng.sample(range(10),4)]
        clocks = b.clocks(rng,seen,rounded,bool(j%2),bool(j//2%2))
        problems = {}
        for k in KINDS:
            # Two views with identical marginal counts but different true mappings.
            if k == "unique":
                a, z, idx = [0,1,2], b.rotate([0,1,2],1+j//4%2), [0,1,2]
            elif k == "shared":
                a, z, idx = [0,1,2], b.rotate([0,1,2],1+j//4%2), [0,0,1]
            else:
                a, z, idx = [0,0,1], [0,1,0], [0,0,1]
            order = list(rng.choice(b.PERMS))
            sides = [a,z]
            rng.shuffle(sides)
            problems[k] = [[(mapping[i],clocks[idx[i]]) for i in order] for mapping in sides]
        result.append((names,aliases,problems))
    assert not pool and len(seen)==144
    return result


def displays():
    result = []
    for j,(names,aliases,problems) in enumerate(blocks()):
        for k in KINDS:
            for side,entries in enumerate(problems[k]):
                for style in STYLES:
                    keys = aliases if style=="similar" else names
                    facts = [(keys[i],clock) for i,clock in entries]
                    ids,times = inventory(render(facts,style)[0])
                    queries = sorted(set(ids))
                    absent = keys[-1]
                    gold = {q:truth(facts,q) for q in queries+[absent]}
                    result.append(dict(block=j,kind=k,side=side,style=style,
                                       facts=facts,ids=ids,times=times,gold=gold,absent=absent))
    return result


def score_rows(boards):
    result = []
    for i,d in enumerate(boards):
        for rotation in range(3):
            facts = b.rotate(d["facts"],rotation)
            assert inventory(render(facts,d["style"])[0]) == (d["ids"],d["times"])
            for q in sorted(set(d["ids"])):
                result.append(dict(index=i,block=d["block"],rotation=rotation,query=q,
                                   prompt=ask(facts,d["style"],q),options=sorted(set(d["times"]))))
    return result


def free_rows(boards):
    design, rules = [], []
    for i,d in enumerate(boards):
        if d["style"] not in ("prose","board"):
            continue
        for q in sorted(d["gold"]):
            row = dict(index=i,block=d["block"],query=q,gold=d["gold"][q])
            rules.append(dict(row,variant="rules",prompt=ask(d["facts"],d["style"],q,True)))
            if d["style"]=="prose" and d["kind"]=="unique" and d["block"]<24 and q!=d["absent"]:
                for variant in VARIANTS:
                    design.append(dict(row,variant=variant,prompt=ask(d["facts"],variant,q)))
    return design+rules


def panels():
    boards = displays()
    scored,free = score_rows(boards),free_rows(boards)
    assert len(boards)==1152 and len(scored)==9216 and sum(len(r["options"]) for r in scored)==21888
    assert len(free)==7440
    previous = {r["prompt"] for rows in b.panels().values() for r in rows}
    previous.update(r["prompt"] for rows in b.c.design().values() for r in rows)
    previous.update(r["prompt"] for split in f.panels().values() for rows in split.values() for r in rows)
    assert previous.isdisjoint(r["prompt"] for r in scored+free)
    left,right = ({r["prompt"] for r in part} for part in (scored,free))
    assert len(left)==len(scored) and len(right)==len(free) and len(left & right)==288
    return boards,scored,free


def manifest():
    assert b.locked()=="351a907f207277a3e3a4858fa875fdb106446959eddba05ce8f06221f41a1cf1"
    assert f.sha(PARENT/"records.sha256")=="87ab3fbdef64eabc9272c0e4021ac708b0d33b9d547939b0c285599161259ac3"
    sources = ("displays.py","readout.py","collect.py","PROTOCOL.md","../selection/freeze.jsonl",
               "../selection/records/records.sha256","../diagnosis/validate_live.py")
    return dict(sources={k:f.sha(HERE/k) for k in sources},
                inputs={k:f.digest(v) for k,v in zip(("boards","scored","free"),panels())})


def locked():
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan = f.read(HERE/"freeze.jsonl")
    assert plan==manifest()
    return f.digest(plan)


if __name__=="__main__":
    print(f.compact(manifest()))
