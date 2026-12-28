"""Pinned, frozen LFM2.5-350M. No adapters, gradient calculation or updates."""
from itertools import groupby
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parent))
import displays as d
from displays import b, f
from live import greedy, p, save, t, vocab
from validate_live import literal, uncached


def prefix(tok, text):
    return literal(tok,dict(prompt=text,system="",prefix=""))


def indices(rows, tok):
    return sorted(range(len(rows)),key=lambda i:len(prefix(tok,rows[i]["prompt"])))


def score(model, tok, rows, audit=False):
    labels = {v:tok.encode(v+"<|im_end|>", add_special_tokens=False)
              for v in sorted({v for row in rows for v in row["options"]})}
    for key,ids in labels.items():
        assert len(ids)==4 and ids[-1]==7 and tok.decode(ids[:-1])==key
    bodies = [prefix(tok,r["prompt"]) for r in rows]
    tasks = [(i,v) for i,r in enumerate(rows) for v in r["options"]]
    tasks.sort(key=lambda item:len(bodies[item[0]]))
    scores = [{} for _ in rows]
    for _,group in groupby(tasks,key=lambda item:len(bodies[item[0]])):
        batch = list(group)
        size = 16 if audit else 48
        for j in range(0,len(batch),size):
            part = batch[j:j+size]
            target = t.tensor([labels[v] for i,v in part])
            if audit:
                x = t.tensor([bodies[i]+labels[v][:-1] for i,v in part],device=p.DEVICE)
                features = model.model(input_ids=x,use_cache=False).last_hidden_state
                out = model.lm_head(features[:,-4:]).float().cpu()
                lp = -t.nn.functional.cross_entropy(out.flatten(0,1),target.flatten(),
                                                     reduction="none").view(-1,4)
            else:
                ids,mask = p.inputs(tok,[rows[i] for i,v in part])
                assert all(ids[k,mask[k].bool()].tolist()==bodies[i] for k,(i,v) in enumerate(part))
                x = t.cat([ids,target[:,:-1]],1)
                m = t.cat([mask,t.ones_like(target[:,:-1])],1)
                out = model(input_ids=x.to(p.DEVICE),attention_mask=m.to(p.DEVICE),
                            use_cache=False,logits_to_keep=4).logits.float().cpu()
                lp = out.log_softmax(-1).gather(2,target[:,:,None]).squeeze(-1)
            assert t.isfinite(lp).all()
            for (i,v),values in zip(part,lp.tolist()):
                assert v not in scores[i]
                scores[i][v] = values
    assert all(sorted(s)==r["options"] for s,r in zip(scores,rows))
    return dict(scores=scores,labels=labels,pieces=vocab(tok,list(labels.values())))


def write_replies(model, tok, rows):
    order = indices(rows,tok)
    prompts = [dict(prompt=rows[i]["prompt"],system="",prefix="") for i in order]
    sequences = greedy(tok,model,prompts,1)[0]
    assert len(sequences)==len(rows)
    ids = [None]*len(order)
    for i,seq in zip(order,sequences):
        ids[i]=seq
    return dict(ids=ids,pieces=vocab(tok,ids))


def validate(model,tok,scored,free,folder,header):
    # Four full blocks span both hour strata and both round-time strata.
    original = {k:f.read(folder/(k+".jsonl")) for k in ("score","free")}
    assert all(row[k]==v for row in original.values() for k,v in header.items())
    subset = [r for r in scored if r["block"]<4]
    new = score(model,tok,subset,True)
    assert all(original["score"]["labels"][v]==ids for v,ids in new["labels"].items())
    fresh = {}
    for i,row in enumerate(free):
        if row["block"]<4:
            before = original["free"]["ids"][i]
            fresh[str(i)] = uncached(model,prefix(tok,row["prompt"]),before,0)
    seqs = list(fresh.values())+original["free"]["ids"]
    return dict(scores=new["scores"],ids=fresh,pieces=vocab(tok,seqs),
                files={k:f.sha(folder/(k+".jsonl")) for k in original})


@t.no_grad()
def run(lab, job):
    lock = d.locked()
    folder = lab/"records"
    dest = folder/(job+".jsonl")
    assert job in ("free","score","audit") and not dest.exists()
    tok,meta = p.setup(lab/"lfm")
    old = f.read(b.MAPS/"maps.jsonl")["meta"]
    assert all(old[k]==val for k,val in meta.items())
    model = p.load_model(lab/"lfm")
    before = p.frozen_signature(model)
    assert f.digest(before)==old["base"]
    model.to(p.DEVICE)
    _,scored,free = d.panels()
    header = dict(freeze=lock,source=f.sha(__file__),base=old["base"])
    start = perf_counter()
    if job=="score":
        result = score(model,tok,scored)
    elif job=="free":
        result = write_replies(model,tok,free)
    else:
        result = validate(model,tok,scored,free,folder,header)
    elapsed = perf_counter()-start
    assert p.frozen_signature(model.cpu())==before
    save(dest,dict(header,**result,seconds=elapsed))
    print(job,round(elapsed,2),"s; frozen parameters verified.",
          len(result.get("ids",[])),"replies and",sum(map(len,result.get("scores",[]))),"candidates.")


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
