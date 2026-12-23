"""Adversarial histories and reference answers. Only wire objects go to C."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import reserve_red as z

m,r,w=z.m,z.r,z.m.w
o=w.o
RESERVATION="84ce9c33612da253eba6669b8f60f7cef134acc8ca5148369519d795988ee672"
FAMILIES=("id","relation","ruling","pending")
EDIT=" Taylor Reed made a 63-yard field goal. The kick is void."


def ask(g,book,op,want,scope="",key=None,**tags):
    question=o.prompt(op,scope)
    n=len(g["queries"])
    w.ask(g,book,question,want,str(op),key)
    batch=g["queries"][n:]
    if key and (n//2+g["step"])%2:
        batch.reverse()
    for x in batch:
        x.update(book=book,**tags)
        if key and x["wire"]["op"]!="review" and "alternative" in tags:
            x["alternative"]=dict(tags["alternative"],status="fresh")
            del x["alternative"]["prior"]
    g["queries"][n:]=batch


def pair(family,i,side):
    """Change one ID, relation or ruling, keeping the payload fixed."""
    lo,hi=20+i%10,41+i//10
    if family in ("id","relation"):
        lo=hi=12+i
    if family=="pending" and i%2:
        lo=hi=18+i//2
    base=w.Log("Cup","closed").play("Mia Lake",lo)
    log=w.Log("Cup","closed")
    if family=="id":
        log.play("Mia Lake",lo,prefix="Play 01: ")
        log.play("Mia Lake",hi,prefix=f"Play 0{1+side}: ",repeat=0 if side else 1)
    elif family=="relation":
        log.play("Mia Lake",lo)
        log.play("Mia Lake",hi,prefix=("Same","Next")[side]+" play: ",repeat=0 if side else 1)
    else:
        log.play("Mia Lake",lo)
        log.play("Lee Vale",hi,("counts","void" if family=="ruling" else "pending")[side])
    return base,log


def common():
    for family in FAMILIES:
        for mode in (("record","game","bare") if family=="id" else ("record","game")):
            name=family+mode
            start,end=w.batch(name,0),w.batch(name,1)
            for j in range(100):
                book=f"g{j}"
                base,log=pair(family,*divmod(j,2))
                tags=dict(family=family,mode=mode,side=j%2,pair=j//2)
                for g,doc in ((start,base),(end,log)):
                    skip=doc.rows[0][2] if mode=="bare" else 0
                    w.record(g,book,doc.text[skip:],doc.rows if mode=="record" else None,
                             "record" if mode=="record" else "game")
                    for op in (("count","max","sum",2) if g is end else ("count","max")):
                        old=o.game(book,1,base,op)
                        key=book+str(op) if op in ("count","max") else None
                        if g is start:
                            w.remember(g,book,o.prompt(op),old,key)
                        want=o.game(book,2,log,op,prior=old if key else None) if g is end else old
                        # The importer has a different row layout: compare original
                        # digit offsets, not the internal numbers of the rows.
                        offsets=[doc.rows[k][3]-skip for k in want["basis"][4]]
                        ask(g,book,op,want,key=key if g is end else None,offsets=offsets,**tags)
            yield start
            yield end


def load_limit():
    g=w.batch("limit",0)
    for j in range(100):
        i,side=divmod(j,2)
        book=f"g{j}"
        other=w.Log("West","closed").play("Lou Nash",99,prefix="Play 00: ")
        log=w.Log("East","closed")
        def add(k,value,state="made",ref=0):
            log.play("Ari Cole",value,state,prefix=f"Play {k:02}: ",repeat=ref)
        yards=[21+(7*k+i)%22 for k in range(30)]
        for k,v in enumerate(yards):
            add(k,v,"missed" if k in (12,15,29) else "made")
        for k in (9,0,6,2,8,5,1,3,7,4):
            add(k,yards[k],"pending" if k<8 else ("void" if k==8 else "counts"),k+1)
        for k in range(30,40):
            add(k,50 if k%2 else 18)
        add(40,50+side)
        text,rows=w.join(other,log)
        assert len(rows)==64 and len(list(o.worlds(log.rows)))==256
        w.record(g,book,text,rows)
        for op in (*o.OPS,1,29,30,37,38,999):
            ask(g,book,op,o.game(book,1,log,op,offset=2),"Game East",pair=i,side=side)
        ask(g,book,"count",o.game(book,1,other,"count"),"Game West")
        ask(g,book,"count",o.expected("count",1,reason="choose_game"))
    yield g


def names():
    g=w.batch("subjects",0)
    for i in range(50):
        for label,actor in (("positive","Lee Vale"),("title","No One"),("sentence","No one")):
            book=label+str(i)
            log=w.Log("Cup","closed").play("Mia Lake",15+i%10)
            log.play(actor,41+i//10)
            if label=="sentence":
                log.rows=[["bad_game",0,len(log.text),5,3,0,0]]
            w.record(g,book,log.text,log.rows)
            for op in ("count","max"):
                want=o.game(book,1,log,op)
                # Under the English negative reading, only the first play counts.
                natural=want if label=="positive" else o.expected(
                    op,1,[book,1,0,3,[1]],1 if op=="count" else 15+i%10)
                ask(g,book,op,want,reading=label,alternative=natural)
    yield g


def sections(pairs):
    lines,rows=[],[]
    start=0
    for site,event in pairs:
        line=f"Bridge {site}. {w.WORDING[event]}"
        lines.append(line)
        rows.append([event,start,start+len(line),start+7,len(site),0,0])
        start+=len(line)+1
    return "\n".join(lines),rows


def passed(book,j,op):
    return o.expected(op,1,[book,1,j,j+1,[]],1)


def separator():
    for order in ("paintFirst","quakeFirst"):
        start,end=w.batch(order,0),w.batch(order,1)
        for j in range(100):
            i,joined=divmod(j,2)
            book=f"b{j}"
            sites=[f"Oak{i}",f"Pine{i}"]
            w.record(start,book,*sections((site,"passed") for site in sites))
            events=[(sites[1],"paint"),(sites[0],"quake")]
            if order=="quakeFirst":
                events.reverse()
            text,rows=sections(events)
            w.record(end,book,text.replace("\n"," ") if joined else text,None if joined else rows)
            for k,site in enumerate(sites):
                for op in ("clearance","inspection"):
                    scope="Bridge "+site
                    key=site+op+str(joined)
                    old=passed(book,k,op)
                    w.remember(start,book,o.prompt(op,scope),old,key)
                    ask(start,book,op,old,scope)
                    hazard=not k and op=="clearance"
                    h=int(order=="paintFirst")
                    want=(o.expected(op,2,[book,2,h,h+1,[]],None,"reinspect",old) if hazard
                          else o.expected(op,2,old["basis"],1,prior=old))
                    ask(end,book,op,want,scope,key,pair=i,side=joined,site=("Oak","Pine")[k])
        yield start
        yield end


def delivery():
    for name in ("newPass","oldPass"):
        for step in range(3):
            g=w.batch(name,step)
            for j in range(100):
                book,site=f"b{j}",f"Oak{j}"
                key="Bridge "+site
                event=("quake","failed")[j%2]
                w.record(g,book,*sections([(site,event if step==1 else "passed")]))
                for op in ("clearance","inspection"):
                    saved=book+op
                    old=passed(book,0,op)
                    middle=(o.expected(op,2,[book,2,0,1,[]],0,prior=old) if event=="failed" else
                            o.expected(op,2,[book,2,0,1,[]],None,"reinspect",old) if op=="clearance"
                            else o.expected(op,2,old["basis"],1,prior=old))
                    want=[old,middle,o.expected(op,3,[book,3,0,1,[]],1,prior=old)][step]
                    if not step:
                        w.remember(g,book,o.prompt(op,key),old,saved)
                    tags=dict(event=event)
                    if step==2 and name=="oldPass":
                        tags["alternative"]=dict(middle,through=3)
                    ask(g,book,op,want,key,saved if step else None,**tags)
            yield g


def capacity():
    sites=[f"Oak{k}" for k in range(50)]
    book="region"
    hazard=sections((site,"quake") for site in sites)
    for name,n in (("full",512),("room",511),("retry",51)):
        start,end=w.batch(name,0),w.batch(name,1)
        w.record(start,book,*sections((site,"passed") for site in sites))
        for i,site in enumerate(sites):
            w.remember(start,book,o.prompt("clearance","Bridge "+site),passed(book,i,"clearance"),site)
        for i in range(n-51):
            w.record(start,"filler"+str(i),*sections([("Far","paint")]))
        if name!="room":
            base,error=("1","full") if name=="full" else ("0","conflict")
            start["reject"].append([dict(op="record",id=book,base=base,text=hazard[0]),error])
        if name!="full":
            w.record(end,book,*hazard)
        for i,site in enumerate(sites):
            old=passed(book,i,"clearance")
            for g in ([start] if name=="full" else [start,end]):
                want=(o.expected("clearance",2,[book,2,i,i+1,[]],None,"reinspect",old)
                      if g is end else o.expected("clearance",1,old["basis"],1,prior=old))
                ask(g,book,"clearance",want,"Bridge "+site,site)
        yield start
        if name!="full":
            yield end


def positions(texts):
    notes={}
    for line in (z.HERE/"positions.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        number,*items=line.split()
        book="nfl_"+number
        raw=texts[book].encode()
        category="open" if "!" in items else "elliptical" if "?" in line else "clear"
        events=[]
        for token in items:
            if token=="!":
                continue
            at,val=token.split(":")
            p=int(at)
            v=int(val.lstrip("-x?"))
            assert raw[p:p+2]==str(v).encode() and not raw[p-1:p].isdigit()
            events.append((p,v,"made" if val.isdigit() else val[0]))
        assert book not in notes and [p for p,v,k in events]==sorted({p for p,v,k in events})
        assert set(r.mentions(texts[book]))<={(p,v) for p,v,k in events}
        notes[book]=(category,events)
    assert list(texts)==list(notes)
    return notes


def articles(path):
    texts=z.reserve(path)
    assert r.digest(r.encoded(z.reservation(texts)))==RESERVATION
    notes=positions(texts)
    for step in (0,1):
        g=w.batch("prose",step)
        for i,(book,t) in enumerate(texts.items()):
            category,events=notes[book]
            w.record(g,book,t+(EDIT if step else ""),None,"game")
            for op in ("count","sum","max"):
                low=o.numeric(op,[(p,v) for p,v,k in events if k=="made"])
                high=o.numeric(op,[(p,v) for p,v,k in events if k in ("made","?")])
                reason=("open" if category=="open" else "pending" if low!=high
                        else "no_score" if low[0] is None else "")
                value,offsets=(None,[]) if reason else low
                want=o.expected(op,step+1,value=value,reason=reason)
                ask(g,book,op,want,mode="game",category=category,offsets=offsets,pair=i,
                    side=step,edited_at=len(t.encode())+EDIT.index("63") if step else None)
        yield g


def phases(path):
    groups=[*common(),*load_limit(),*names(),*separator(),*delivery(),*capacity(),*articles(path)]
    assert len(w.manifest(groups))==len(groups)
    for g in groups:
        keys=[x["wire"].get("key",x["wire"]["id"]) for x in g["writes"]]
        assert len(set(keys))==len(keys) and keys and g["queries"]
        assert all(len(x["wire"]["text"].encode())<16384 for x in g["writes"])
    return groups
