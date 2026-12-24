"""Preserve the sealed time-of-write comparison, including cycle regressions."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from consolidate import ATTENTION, HERE, verify
from compare import inputs
from measure import DEC, AFTER, CHOICE, LENGTH, POSITION, original
from collect_attention import archive, completions
from audit import credits
from stream import ROOT, digest, load, save, sources


def inspect(base,first,root):
    t=memoryview((base/"tape/train.bin").read_bytes()).cast("I")
    edges=set(zip(t,t[1:]))
    words=load(base/"tape/vocab.json")
    vocab={s:i for i,s in enumerate(words)}
    def spell(x):
        return words[x] if x>0 else "<END>" if not x else None
    def decisions(r):
        return DEC.iter_unpack((r/"eval/learned-forced.bin").read_bytes())
    tape=memoryview((root/"eval/forced.bin").read_bytes()).cast("i")
    evidence=defaultdict(Counter)
    by_length=defaultdict(Counter)
    examples=[]
    history=[]
    row=1
    for y,x,d in zip(tape,decisions(first),decisions(root),strict=True):
        if not y:
            history.clear()
            row+=1
            continue
        if (y<0 or words[y].encode().strip()) and d[LENGTH] and d[4]!=d[AFTER]:
            novel=(history[-1],d[4]) not in edges
            c=evidence["new" if novel else "known"]
            c["offered"]+=1
            c["immediate"]+=x[CHOICE]==d[4]
            c["accepted"]+=d[CHOICE]==d[4]
            if d[CHOICE]!=d[AFTER]:
                c["gains"]+=d[CHOICE]==y
                c["losses"]+=y>=0 and d[AFTER]==y
                if novel:
                    original.compare(by_length[d[LENGTH]],d[CHOICE],d[AFTER],y)
            if row==64 and len(history) in (112,113):
                k=d[POSITION]-1
                assert history[k]==d[4] and history[k-d[LENGTH]:k]==history[-d[LENGTH]:]
                examples.append(dict(row=row,position=len(history),earlier_position=k,
                    matched=[spell(i) for i in history[-d[LENGTH]:]],actual=spell(y),
                    earlier=spell(d[4]),trained_transition=not novel,
                    immediate=spell(x[CHOICE]),delayed=spell(d[CHOICE])))
        history.append(y)
    status=Counter()
    prompt=Counter()
    traces=DEC.iter_unpack((root/"eval/learned-free.bin.trace").read_bytes())
    def responses(r):
        return original.lines(r/"eval/learned-free.jsonl")
    for old,item in zip(responses(first),responses(root),strict=True):
        assert old["row"]==item["row"] and old["prompt"]==item["prompt"]
        status[old["status"]+"_to_"+item["status"]]+=1
        prefix=[vocab.get(w,-1) for w in item["prompt"].split(" ")]
        x=prefix[-1]
        changed=later=False
        for j in range(item["emitted_units"]+(item["status"]!="cycle")):
            d=next(traces)
            if d[CHOICE]!=d[AFTER] and (x,d[CHOICE]) not in edges:
                assert d[POSITION] and prefix[d[POSITION]-1]==d[CHOICE]
                changed=True
                later|=j>0
                prompt["emissions"]+=1
            x=d[CHOICE]
        if changed:
            prompt["responses"]+=1
            prompt["later_than_first"]+=later
            prompt[item["status"]]+=1
    assert next(traces,None) is None
    table=credits(root/"run")
    absent=sum(key&7==4 and bool(key&(32<<9)) for key,fine in table)
    return dict(credit_without_transition=absent,evidence=evidence,new_by_length=by_length,
                examples=examples,status_changes=status,prompt_transfers=prompt)


def preserve(base,first,root,old,audit,out):
    trained=verify(base,first,root/"run")
    folder=root/"eval"
    result=load(folder/"validation.json")
    assert result["inputs"]==inputs(base,first,root,old,audit)
    for n,sha in result["recordings"].items():
        assert digest(folder/n)==sha
    receipt=load(root/"replay.json")
    assert receipt["reader"]==digest(HERE/"audit.py") and receipt["common"]==digest(ATTENTION/"replay_choices.py")
    assert receipt["validation"]==digest(folder/"validation.json")
    trace=inspect(base,first,root)
    c=trace["evidence"]["new"]
    assert c["accepted"]==result["forced"]["stages"]["binding_absent_from_training"]["changed"]
    assert sum(row["gains"] for row in trace["new_by_length"].values())==c["gains"]
    assert sum(row["losses"] for row in trace["new_by_length"].values())==c["losses"]
    scripts=[HERE/n for n in ("PLAN.md","clock.cpp","consolidate.py","compare.py","audit.py",
                               "preserve.py","generate.py")]
    hashes=sources(scripts+[ATTENTION/"results.json"])
    out.mkdir(parents=True,exist_ok=False)
    save(out/"results.json",dict(training=trained,validation=result,reconstruction=receipt,
                                 transfer=trace,completions=completions(base,folder,result),sources=hashes))
    files=[ROOT/n for n in hashes]
    files.extend(p for d in (root/"run",folder) for p in sorted(d.rglob("*")) if p.is_file())
    archive(out,"wikitext2-consolidation",files+[root/"replay.json",out/"results.json"])
    print(trace["evidence"],trace["examples"],trace["status_changes"],trace["prompt_transfers"])


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=7:
        sys.exit("python -IB preserve.py CONSEQUENCES ATTENTION CONSOLIDATION PLASTICITY ORIGINAL_AUDIT NEW_OUT")
    preserve(*map(Path,sys.argv[1:]))
