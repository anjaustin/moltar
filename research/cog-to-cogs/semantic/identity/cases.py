"""Everything sent to either reader is built by requests(). Never send gold."""
from itertools import product
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lock_build as lock
import rerun

HERE, r, p = lock.HERE, lock.r, rerun.p
IMPLEMENTATION = "f7b720069c95c91e48813b416a134a2f2d4868412326db3efcfbda8c68775d54"
COUNT = p.QUESTIONS[4]


def case(key, text, events, op="count", question=COUNT, witnesses=()):
    """No events denotes a required refusal, never an empty game."""
    raw = text.encode()
    assert len(raw) < 16384 and op in p.OPS
    assert sorted(set(i for i,n in events)) == [i for i,n in events]
    for i,n in events:
        assert abs(n) in range(10,100) and raw[i:i+2] == str(abs(n)).encode()
    for primary, secondary in witnesses:
        assert primary in dict(events) and primary < secondary
        assert raw[primary:primary+2] == raw[secondary:secondary+2]
    return dict(key=key, text=text, events=list(events), witnesses=sorted(witnesses),
                op=op, question=question)


def historical(path, train, ledger):
    old, _ = r.select(path)
    questions = [qa["question"] for _, _, qa in old["train"] + old["dev"]]
    source = [s for _, s, _ in old["train"] + old["dev"]]
    texts = [(s, r.change(s)) for s in source]
    for i in (200,400):
        for _, qa, _, versions in rerun.later(train, ledger[i:i+200]):
            questions.append(qa["question"])
            texts.append([s for s,_ in versions])
    for j, rec in enumerate(ledger):
        text = texts[j//2][j%2]
        assert r.digest(text) == rec["source"]
        events = list(map(tuple,rec["events"]))
        links = []
        if rec["panel"] == 3 and rec["i"]//2 in (36,56,90):
            offsets = [m.start() for m in re.finditer(rb"\b\d\d(?:-yard| yd) FG\b",text.encode())]
            assert len(offsets) == len(events)
            links = [(at, other) for (at,_),other in zip(events, offsets)]
        yield case(rec["report"], text, events, rec["op"], questions[j//2], links)


def transfer(reports):
    lines = (HERE/"positions.txt").read_text().splitlines()
    assert len(lines) == len(reports) == 28
    seen = set()
    for line in lines:
        idx, group, *fields = line.split()
        key = "nfl_"+idx
        text = reports[key]
        assert key not in seen and (group=="scope") == (not fields)
        seen.add(key)
        events, links = [], []
        for field in fields:
            pos,n,*other = map(int,field.split(":"))
            events.append((pos,n))
            if other:
                links.append((pos,other[0]))
        table = text.find(" Q1 - ")
        if table < 0:
            table = text.find(" Q2 - ")
        if table >= 0:
            start = len(text[:table].encode())
            rows = [m.start() for m in re.finditer(rb"\b\d\d(?:-yard| yd) FG\b",text.encode())
                    if m.start()>=start]
            assert sorted([i for i,n in events if i>=start] + [j for _,j in links]) == rows
            assert group == ("paired" if len(links)==len(rows) else "partial")
        else:
            assert group in ("plain","scope")
        yield dict(case(key,text,events,witnesses=links), group=group)


def digits(text):
    return [m.start() for m in re.finditer(rb"\b\d\d(?=-yard field goal)",text.encode())]


def collisions(family):
    for j,(low,high) in enumerate(product(range(20,30),range(40,45))):
        a = f"Sam Bell made a {low}-yard field goal."
        b = f"Jo Park made a {high}-yard field goal."
        if family=="id":
            texts = [f"Play 01: {a} Play 02: {b} Play {num}: {b}" for num in ("02","03")]
        elif family=="relation":
            texts = [f"{a} {b} {ref} play: {b}" for ref in ("Same","Next")]
        else:
            assert family=="ruling"
            texts = [f"{a} {b} The kick {word}." for word in ("counted","is void")]
        assert len(texts[0])==len(texts[1]) and digits(texts[0])==digits(texts[1])
        for side,text in enumerate(texts):
            locations = digits(text)
            values, links = [low,high], []
            if family=="ruling":
                if side:
                    values[-1] = -high
            elif side:
                values.append(high)
            else:
                links.append((locations[1],locations[2]))
            yield case(family+str(j),text,list(zip(locations,values)),witnesses=links)


def table_example(n, change=False, fault=None):
    # Every pair starts with two genuine equal-distance scores. Change only
    # the second play, in both accounts. The table can be in either order.
    a = 20+n%25
    b = a+6 if change else a
    q = 1 if n%2 else 3
    quarter = "first" if q==1 else "third"
    unit = "-yard" if (n//2)%2 else " yd"
    name = "Jo Park" if q==1 else "Sam Bell"
    team = "DAL" if q==1 else "CHI"
    score = "3-3" if q==1 else "CHI 6-0"
    if fault=="ambiguous":
        name, team, score = "Sam Bell", "CHI", "CHI 6-0"
    opening = f"In the first quarter, Sam Bell made a {a}-yard field goal."
    other = f"In the {quarter} quarter, {name} made a {b}-yard field goal."
    first = f"Q1 - CHI - 7:09 - Sam Bell {a}{unit} FG (CHI 3-0)"
    last = f"Q{q} - {team} - 2:17 - {name} {b}{unit} FG ({score})"
    if fault=="actor":
        last = last.replace(name,"Mo King")
    if fault=="period":
        last = "Q4"+last[2:]
    if fault=="value":
        last = last.replace(f" {b}{unit}",f" {b+1}{unit}")
    if fault=="status":
        other = other.replace("made","missed")
    rows = [first,last]
    if fault=="missing":
        rows.pop()
    if fault=="extra":
        rows.append(f"Q4 - CHI - 1:32 - Sam Bell 27{unit} FG (CHI 9-0)")
    if fault=="swapped":
        assert a!=b
        rows = [first.replace(f" {a}{unit}",f" {b}{unit}"),
                last.replace(f" {b}{unit}",f" {a}{unit}")]
    if n>=25:
        rows.reverse()
    text = " ".join([opening,other,*rows])
    if fault and fault!="ambiguous":
        return case(f"{fault}{n}",text,[])
    x,y = digits(text)
    links = [(i,text.index(row)+row.index(f" {v}{unit}")+1)
             for i,row,v in [(x,first,a),(y,last,b)]]
    return case(f"{fault or 'table'}{n}",text,[(x,a),(y,b)],witnesses=links)


# Each replacement is independently optional. No replacement touches a
# signed quantity's digits. For the few that span a distance, map by order.
EDITS = {
    17:[("after a penalty on Alshon Jeffery forced the Bears to kick a 46-yard field goal, "
         "the score was nullified by Corey Wootton's holding penalty",
         "the Bears missed a 46-yard field goal")],
    20:[("field-goal","field goal"),("rather than attempt a ","they missed a ")],
    25:[("would nail a ","nailed a ")],
    30:[("the Redskins would block a 35-yard field goal try by Vanderjagt",
         "Vanderjagt missed a 35-yard field goal")],
    33:[("attempted and failed a ","missed a ")],
    42:[("blocked a 38-yard field goal attempt by","saw a missed 38-yard field goal by"),
        ("decided to send Janikowski onto the field for a ","scored on a ")],
    59:[("helped the Chiefs get a ","got a ")],
    69:[("Khalif Barnes","Khalid Barnes"),("lead didn't last very long","lead faded quickly")],
    78:[("were forced to settle for a ","settled for a ")],
    82:[("would get a 38-yard","got a 38-yard")],
    88:[("wrapped around a Matt Prater","with a Matt Prater")],
    96:[("26-yarder","26-yard field goal")],
}


def interventions(history):
    for j in sorted([*EDITS,36,56,90]):
        old = history[400+2*j]
        source = old["text"]
        if j not in EDITS:
            before,after = ("-yard FG"," yd FG") if j==56 else (" yd FG","-yard FG")
            changes = [("remove",source.split(" Q1 - ")[0]), ("unit",source.replace(before,after))]
        else:
            changes = []
            for bits in product("01",repeat=len(EDITS[j])):
                if "1" not in bits:
                    continue
                text = source
                for bit,(a,b) in zip(bits,EDITS[j]):
                    assert text.count(a)==1
                    if bit=="1":
                        text = text.replace(a,b)
                changes.append(("".join(bits),text))
        for label,text in changes:
            assert source != text
            nums = lambda s:[m.start() for m in re.finditer(rb"\d+",s.encode())]
            original, new = nums(source), nums(text)
            events = [(new[original.index(i)],val) for i,val in old["events"]]
            links = [] if label=="remove" else [
                (i,new[original.index(sec)]) for i,sec in old["witnesses"]]
            yield case(f"{j}-{label}",text,events,old["op"],old["question"],links)


def phases(path):
    train, _, ledger, selected = lock.res.data(path)
    assert r.digest(r.encoded(lock.res.manifest(selected))) == lock.RESERVE
    history = list(historical(path,train,ledger))
    for block in range(3):
        rows = history[block*200:(block+1)*200]
        for side in (0,1):
            yield f"old{block+1}",side,rows[side::2]
    yield "rewrites",0,list(interventions(history))
    for family in ("id","relation","ruling"):
        rows = list(collisions(family))
        for side in (0,1):
            # Even report ID and revision must match for a collision.
            yield family+str(side),0,rows[side::2]
    for side in (0,1):
        yield "table",side,[table_example(i,side) for i in range(50)]
    yield "ambiguous",0,[table_example(i,True,"ambiguous") for i in range(1,50,2)]
    for step in (0,1,2):
        yield "correction",step,[
            table_example(i,step>0,fault if step==1 else None)
            for fault in ("actor","period","value","status","missing","extra","swapped")
            for i in (0,3,25,26)]
    yield "transfer",0,list(transfer(selected))
    for i in range(4):
        rows = [history[400+2*j+k] for j in (36,56,90) for k in (0,1)]
        yield "timing"+str(i),0,(rows if i%2==0 else rows[::-1])*10


def requests(group, base, rows):
    inputs, queries = [], {"primary":[], "sentence":[], "seven":[]}
    for j,x in enumerate(rows):
        key = f"g{j}"
        inputs.append(p.t.put(x["text"],key,base,"game"))
        queries["primary"].append(p.t.ask(x["question"],key))
        queries["sentence"].append(dict(queries["primary"][-1],op="explain"))
        queries["seven"].extend(p.t.ask(q,key) for q in p.QUESTIONS)
    return inputs, queries


def signed(groups):
    values = [[n for _,n in x["events"]] for _,_,rows in groups for x in rows if x["events"]]
    return "".join(" ".join(map(str,[len(xs),*xs]))+"\n" for xs in values).encode()
