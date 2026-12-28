"""Independent numerical replication plus one explicit post-discovery safety stress test."""
from pathlib import Path
from random import Random
import re
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parent))
import displays as d
from displays import b,f

HERE = d.HERE
RECORDS = HERE/"replication"


def panels():
    original,scores,written = d.panels()
    rng = Random(1149023)
    used = {x for rows in b.panels().values() for r in rows for x in re.findall(d.ID,r["prompt"])}
    used.update(q[:3] for z in original for q in z["gold"])
    pool = [str(x) for x in range(100,1000) if str(x) not in used]
    assert len(pool)==280
    rng.shuffle(pool)
    seen = {v for z in original for v in z["times"]}
    defaults = [(h,m) for h in range(24) for m in (0,30) if f.clock(h*60+m) not in seen]
    assert len(defaults)==24
    rng.shuffle(defaults)
    clocks = {(int(x[:2]),int(x[3:])) for x in seen}
    result = []
    for j in range(48):
        names = [pool.pop() for _ in range(4)]
        prefix = pool.pop()
        aliases = [prefix+str(k) for k in rng.sample(range(10),4)]
        values = b.clocks(rng,clocks,defaults,bool(j%2),bool(j//2%2))
        for kind in d.KINDS:
            if kind=="repeat":
                worlds = [[0,0,1],[0,1,0]]
            else:
                worlds = [[0,1,2],b.rotate([0,1,2],1+j//4%2)]
            ticks = [0,1,2] if kind=="unique" else [0,0,1]
            order = rng.sample(range(3),3)
            rng.shuffle(worlds)
            for side,world in enumerate(worlds):
                for style in d.STYLES:
                    keys = aliases if style=="similar" else names
                    facts = [(keys[world[i]],values[ticks[i]]) for i in order]
                    ids,times = d.inventory(d.render(facts,style)[0])
                    queries = sorted(set(ids))+[keys[-1]]
                    result.append(dict(block=j,kind=kind,side=side,style=style,facts=facts,
                                       ids=ids,times=times,gold={q:d.truth(facts,q) for q in queries},
                                       absent=keys[-1]))
    assert not defaults and len(clocks)==288
    scored = d.score_rows(result)
    free = d.free_rows(result)
    added = [dict(r,variant="bus table rules",prompt=d.ask(result[r["index"]]["facts"],2,r["query"],True))
             for r in free if r["variant"]=="rules" and result[r["index"]]["style"]=="prose"]
    assert len(added)==1056 and len(free)==7440
    previous = {r["prompt"] for r in scores+written}
    previous.update(r["prompt"] for rows in b.c.design().values() for r in rows)
    previous.update(r["prompt"] for split in f.panels().values() for rows in split.values() for r in rows)
    assert previous.isdisjoint(r["prompt"] for r in scored+free+added)
    assert len({r["prompt"] for r in free+added})==8496
    return result,scored,free+added


def manifest():
    parent = d.locked()
    assert parent=="a88e894e70cfa08f194e1fba96d03b95e9d94b510e9da1d5d83c2ebacfef2be3"
    return dict(parent=parent,sources={k:f.sha(HERE/k) for k in
                ("replication.py","REPLICATION.md","evaluate_access.py")},
                inputs={k:f.digest(v) for k,v in zip(("boards","scored","free"),panels())})


def locked():
    if not __debug__:
        raise RuntimeError("Assertions required")
    value = f.read(HERE/"replication.jsonl")
    assert value==manifest()
    return f.digest(value)


def collect(lab,job):
    import collect as c
    header = dict(source=f.sha(__file__),freeze=locked())
    folder = lab/"replication"
    path = folder/(job+".jsonl")
    assert job in ("score","free","audit") and not path.exists()
    tok,meta = c.p.setup(lab/"lfm")
    old = f.read(b.MAPS/"maps.jsonl")["meta"]
    assert all(old[k]==v for k,v in meta.items())
    model = c.p.load_model(lab/"lfm")
    before = c.p.frozen_signature(model)
    header["base"] = f.digest(before)
    assert header["base"]==old["base"]
    model.to(c.p.DEVICE)
    _,scored,free = panels()
    start = perf_counter()
    with c.t.no_grad():
        if job=="score":
            result = c.score(model,tok,scored)
        elif job=="free":
            result = c.write_replies(model,tok,free)
        else:
            result = c.validate(model,tok,scored,free,folder,header)
    assert before==c.p.frozen_signature(model.cpu())
    elapsed = perf_counter()-start
    c.save(path,dict(header,**result,seconds=elapsed))
    print(job,round(elapsed,2),"seconds; replica parameter hashes verified;",
          len(result.get("ids",[])),"sequences and",sum(map(len,result.get("scores",[]))),"candidates")


def load(folder=RECORDS,seal=False):
    import evaluate_access as e
    lock = locked()
    hashes = e.ledger(folder)
    path = folder/"records.sha256"
    if not seal:
        assert path.read_text()==hashes
    boards,scored,free = panels()
    e.check_design(boards,scored,free)
    data,pieces = e.records(folder,lock,"replication.py")
    assert set(data["score"]["labels"])=={v for r in scored for v in r["options"]}
    mats = e.matrices(boards,scored,data["score"]["scores"])
    decided = e.decisions(boards,mats)
    outputs = [e.decode(seq,pieces) for seq in data["free"]["ids"]]
    assert len(outputs)==len(free) and len(data["audit"]["ids"])==1152
    check = e.audit(data,pieces,boards,scored,free,outputs,decided)
    stats,factors = e.summarize(boards,decided,free[:7440],outputs[:7440])
    # The added prompts are matched to the original prose rule queries by index and ID.
    requests = [(i,r) for i,r in enumerate(free[:7440])
                if r["variant"]=="rules" and boards[r["index"]]["style"]=="prose"]
    extra = outputs[:7440]
    for j,(i,r) in enumerate(requests,7440):
        assert all(free[j][k]==r[k] for k in ("block","index","query","gold"))
        extra[i] = outputs[j]
    added = e.summarize(boards,decided,free[:7440],extra)[0]["prose","rules"]
    if seal:
        assert e.ledger(folder)==hashes
        with path.open("x") as out:
            out.write(hashes)
    return stats,factors,check,added


if __name__=="__main__":
    if len(sys.argv)==1:
        print(f.compact(manifest()))
    elif sys.argv[1] in ("--verify","--seal"):
        import evaluate_access as e
        folder = Path(sys.argv[2]) if len(sys.argv)>2 else RECORDS
        stats,_,check,_ = load(folder,sys.argv[1]=="--seal")
        print(f.sha(folder/"records.sha256"),check)
        for style in d.STYLES:
            print(style,e.assessment(stats,style))
    else:
        collect(Path(sys.argv[1]),sys.argv[2])
