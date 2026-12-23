"""Build input and reference ledgers separately; only 'wire' goes to the CLI."""
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import oracle as o
sys.path.insert(0,str(HERE.parent/"identity"))
import cases as prior

r = prior.r
OUT = r.OUT.parent/"semantic-context"
STEPS = ("min","max","first","last","count","sum","range",1,2,3,4)


class Log:
    """Render controlled evidence from explicit event annotations."""
    def __init__(self,scope,stage):
        start = f"Game {scope}. "
        self.text = start+{"half":"Halftime. ","partial":"Final. ",
                           "closed":"Final. All attempts are listed. "}[stage]
        self.rows = [[stage,0,len(self.text),5,len(scope),0,0]]

    def add(self,kind,text,yards=0,ref=0):
        if len(self.rows)>1:
            self.text+=" "
        start = len(self.text)
        self.text+=text
        pos = start+text.index(str(yards)+"-yard") if yards else 0
        n = len(str(yards)) if yards else 0
        self.rows.append([kind,start,len(self.text),pos,n,ref,yards])

    def play(self,who,yards,status="made",prefix="",repeat=0):
        verb = "missed" if status=="missed" else "made"
        pos = repeat or len(self.rows)
        self.add("repeat" if repeat else verb,f"{prefix}{who} {verb} a {yards}-yard field goal.",yards,pos)
        if status in ("counts","void","pending"):
            tail = dict(counts="counted",void="is void",pending="is under review")[status]
            self.add(status,f"The kick {tail}.",ref=pos)
        return self

    def unreadable(self):
        self.text+="The official record is illegible."
        self.rows[0][:3]=["bad_game",0,len(self.text)]
        return self


def join(*logs):
    text,rows = "",[]
    for log in logs:
        if text:
            text+="\n"
        shift,offset = len(text),len(rows)
        text+=log.text
        for k,b,e,at,n,j,v in log.rows:
            rows.append([k,b+shift,e+shift,at+shift if n else 0,n,j+offset if j else 0,v])
    return text,rows


def batch(name,step):
    return dict(name=name,step=step,writes=[],queries=[],reject=[])


def record(g,book,text,rows,mode="record"):
    w = dict(op=mode,id=book,text=text,base=str(g["step"]))
    g["writes"].append(dict(wire=w,rows=rows))


def ask(g,book,question,want,label,key=None):
    if key:
        g["queries"].append(dict(wire=dict(op="review",id=key),want=want,label=label,question=question))
        want = dict(want,status="fresh")
        del want["prior"]
        label="direct"
    g["queries"].append(dict(wire=dict(op="explain",id=book,text=question),want=want,label=label))


def remember(g,book,question,want,key):
    w = dict(op="remember",id=book,key=key,base=str(g["step"]+1),text=question)
    g["writes"].append(dict(wire=w,claim=o.receipt(want)))


def controlled():
    for family in ("id","relation","ruling"):
        old = list(prior.collisions(family))
        for side in range(2):
            g=batch(family,side)
            for i,(lo,hi) in enumerate(product(range(20,30),range(40,45))):
                name = f"g{i}"
                log = Log("East","closed")
                if family=="id":
                    log.play("Sam Bell",lo,prefix="Play 01: ").play("Jo Park",hi,prefix="Play 02: ")
                    log.play("Jo Park",hi,prefix=f"Play 0{side+2}: ",repeat=0 if side else 2)
                elif family=="relation":
                    log.play("Sam Bell",lo).play("Jo Park",hi)
                    log.play("Jo Park",hi,prefix="Next play: " if side else "Same play: ",repeat=0 if side else 2)
                else:
                    log.play("Sam Bell",lo).play("Jo Park",hi,"void" if side else "counts")
                assert log.text[log.rows[0][2]:]==old[2*i+side]["text"]
                record(g,name,*join(log))
                for op in o.OPS:
                    ask(g,name,o.prompt(op),o.game(name,side+1,log,op),"primary" if op=="count" else "other")
            yield g

    g=batch("scope",0)
    for i in range(50):
        name = f"g{i}"
        a = Log("East","closed").play("Jo Park",20+i)
        b = Log("West","closed").play("Jo Park",21+i).play("Jo Park",21+i,prefix="Next play: ")
        logs = [a,b] if i%2 else [b,a]
        record(g,name,*join(*logs))
        for scope,log in (("East",a),("West",b)):
            offset = 0 if logs[0]==log else len(logs[0].rows)
            for op in o.OPS:
                ask(g,name,o.prompt(op,"Game "+scope),o.game(name,1,log,op,offset),
                    "primary" if op=="count" else "other")
        for op in o.OPS:
            ask(g,name,o.prompt(op),o.expected(op,1,reason="choose_game"),"ambiguous")
        ask(g,name,o.prompt("count","Game North"),o.expected("count",1,reason="absent"),"missing")
    yield g

    for step,stage in enumerate(("half","partial","closed")):
        g = batch("coverage",step)
        for i in range(50):
            name = f"g{i}"
            log = Log("Day",stage).play("Jo Park",20+i%10).play("Sam Bell",40+i//10).play("Ann Lee",31)
            if step==2:
                log.play("Lee Fox",50+i//10)
            record(g,name,*join(log))
            for op in (*STEPS,5):
                ask(g,name,o.prompt(op),o.game(name,step+1,log,op),"coverage")
        yield g

    g=batch("worlds",0)
    for stage in ("half","partial","closed"):
        for n in range(4):
            for states in product(("made","void","pending","missed"),repeat=n):
                name = "x"+str(len(g["writes"]))
                log = Log("Field",stage)
                if not n:
                    log.add("empty","No field goals were attempted.")
                for j,state in enumerate(states):
                    log.play(("Jo Park","Sam Bell","Lee Fox")[j],(40,21,40)[j],state)
                record(g,name,*join(log))
                for op in STEPS:
                    ask(g,name,o.prompt(op),o.game(name,1,log,op),stage)
    yield g


WORDING = dict(passed="The inspection passed.",failed="The inspection failed.",
               paint="The bridge was repainted.",quake="An earthquake occurred.")


def bridge():
    original={}
    for step in range(6):
        g=batch("bridge",step)
        for i in range(50):
            book,site = f"b{i}",f"Oak{i}"
            outcome = "failed" if i%2 else "passed"
            second = "passed" if i%2 else "failed"
            event = ["passed","quake","paint","quake",outcome,second][step]
            subject = f"Pine{i}" if step==1 else site
            text = f"Bridge {subject}. {WORDING[event]}"
            record(g,book,text,[[event,0,len(text),7,len(subject),0,0]])
            for op in ("inspection","clearance"):
                q = o.prompt(op,"Bridge "+site)
                key = op+str(i)
                suspended = step==3 and op=="clearance"
                src = step+1 if suspended or step>=4 else 1
                value = None if suspended else int(step<4 or event=="passed")
                reason = "reinspect" if suspended else ""
                want = o.expected(op,step+1,[book,src,0,1,[]],value,reason,original.get(key))
                if not step:
                    original[key]=want
                    remember(g,book,q,want,key)
                ask(g,book,q,want,op,key if step else None)
        yield g


def timelines():
    """All length-three continuations of a passing inspection."""
    for step in range(4):
        g=batch("timelines",step)
        for i,tail in enumerate(product(WORDING,repeat=3)):
            book = f"t{i}"
            events = ("passed",)+tail[:step]
            last = max(j for j,k in enumerate(events) if k in ("passed","failed"))
            subject = f"Bay{i}"
            event = events[-1]
            text = f"Bridge {subject}. {WORDING[event]}"
            record(g,book,text,[[event,0,len(text),7,len(subject),0,0]])
            for op in ("inspection","clearance"):
                key = f"{op}_{i}"
                q = o.prompt(op,"Bridge "+subject)
                old = o.expected(op,1,[book,1,0,1,[]],1)
                if not step:
                    remember(g,book,q,old,key)
                hazards = [j for j,k in enumerate(events) if j>last and k=="quake"]
                if op=="clearance" and hazards:
                    want = o.expected(op,step+1,[book,hazards[-1]+1,0,1,[]],None,"reinspect",old)
                else:
                    want = o.expected(op,step+1,[book,last+1,0,1,[]],int(events[last]=="passed"),
                                      prior=old if step else None)
                ask(g,book,q,want,op,key if step else None)
        yield g


def game_changes():
    original={}
    for step in range(7):
        g=batch("updates",step)
        for i in range(50):
            book = f"b{i}"
            v = 35+i
            first = Log("Red","closed").play("Jo Park",v).play("Sam Bell",15)
            changes = [first,Log("Blue","closed").play("Jo Park",v+2),
                       Log("Red","half").play("Jo Park",v).play("Sam Bell",15),
                       Log("Red","closed").play("Jo Park",v+1).play("Sam Bell",15),
                       Log("Red","closed").unreadable(),
                       Log("Red","closed").play("Jo Park",v).play("Sam Bell",15,"void"),first]
            record(g,book,*join(changes[step]))
            for op in ("max",2,"count"):
                q = o.prompt(op,"" if op=="count" else "Game Red")
                key = f"k{op}_{i}"
                if step and op=="count":
                    want = o.expected(op,step+1,reason="choose_game",prior=original[key])
                else:
                    ref = 0 if step==1 else step
                    want = o.game(book,ref+1,changes[ref],op,through=step+1,prior=original.get(key))
                if not step:
                    original[key]=want
                    remember(g,book,q,want,key)
                ask(g,book,q,want,"threshold" if op==2 else op,key if step else None)
            g["reject"].append([dict(op="record",id=book,base=str(step),text=first.text),"conflict"])
        g["reject"].append([dict(op="record",id="b0",base=str(step+1),text="x",typo="1"),"invalid"])
        g["reject"].append([dict(op="remember",id="b0",key="forbidden",base=str(step+1),
                                 text="What is the temperature?"),"unsupported"])
        yield g


def history(path):
    # Gold and historical reference grades never enter the reader or its inputs.
    for name,step,rows in prior.phases(path):
        if name not in ("old1","old2","old3","transfer"):
            continue
        for mode in (("game","record") if name=="transfer" else ("game",)):
            g=batch("raw" if mode=="record" else name,step)
            for i,x in enumerate(rows):
                book = f"g{i}"
                record(g,book,x["text"],None,mode)
                for op,q in [(x["op"],x["question"]),*((op,o.QUESTIONS[op]) for op in o.OPS)]:
                    events = [(j,v) for j,v in x["events"] if v>0]
                    v,positions = o.numeric(op,events) if events else (None,[])
                    target = dict(op=op,value=v,positions=positions,report=x["key"])
                    label = "primary" if len(g["queries"])%8==0 else "other"
                    ask(g,book,q,target,label)
            yield g


def phases(path):
    groups = [*controlled(),*bridge(),*timelines(),*game_changes(),*history(path)]
    for g in groups:
        assert g["writes"] and g["queries"]
        assert len({obj["wire"].get("key",obj["wire"]["id"]) for obj in g["writes"]})==len(g["writes"])
        assert all(len(obj["wire"]["text"].encode())<16384 for obj in g["writes"])
        # Alternate the order of the fresh and saved paths within a phase.
        if g["name"] in ("updates","bridge","timelines") and g["step"]:
            qs=g["queries"]
            for j in range(0,len(qs),2):
                if (j//2+g["step"])%2:
                    qs[j:j+2]=qs[j:j+2][::-1]
    return groups


def label(g):
    return f'{g["name"]}-{g["step"]}'


def manifest(groups):
    return {label(g):r.digest(r.encoded(g)) for g in groups}


if __name__=="__main__":
    for g in phases(Path(sys.argv[1])):
        print(label(g),len(g["writes"]),len(g["queries"]),len(g["reject"]))
