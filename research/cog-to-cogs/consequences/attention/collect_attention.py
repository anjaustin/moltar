"""Audit visibility of responses from the current row, then archive the run."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from measure import AFTER, BINDING, CHOICE, DEC, LENGTH, POSITION, HERE, PARENT, original, validate
from stream import ROOT, digest, load, save, sources
sys.path.insert(0,str(PARENT))
from collect import archive
from replay import block


def visibility(base,run,out):
    # An episode proposal reports an earlier observed probe/answer pair.
    # Was that pair already in the persistent bank before this row?
    words=load(base/"tape/vocab.json")
    persistent=set()
    stats=defaultdict(Counter)
    examples={}
    for training in (True,False):
        raw=base/"tape/train.bin" if training else out/"forced.bin"
        data=run/"choices.bin" if training else out/"learned-forced.bin"
        tape=memoryview(raw.read_bytes()).cast("i")
        decisions=DEC.iter_unpack(data.read_bytes())
        earlier=set()
        row,j,x=1,0,0
        for y,d in zip(tape,decisions,strict=True):
            if d[LENGTH] and d[AFTER]!=d[BINDING]:
                pair=x,d[BINDING]
                assert pair in earlier
                if training or y<0 or (y and words[y].encode().strip()):
                    group=("train" if training else "validation")+("_known" if pair in persistent else "_new")
                    c=stats[group]
                    selected=d[CHOICE]==d[BINDING]
                    c["offered"]+=1
                    c["offered_correct"]+=y==d[BINDING]
                    c["incumbent_correct"]+=y>=0 and y==d[AFTER]
                    c["selected"]+=selected
                    c["gains"]+=selected and y==d[BINDING]
                    c["losses"]+=selected and y>=0 and y==d[AFTER]
                    if not training and y==d[BINDING]:
                        key=group+("_accepted" if selected else "_passed")
                        examples.setdefault(key,dict(row=row,position=j,probe=words[x],actual=words[y],
                            incumbent=words[d[AFTER]] if d[AFTER]>=0 else None,
                            earlier_position=d[POSITION]-1,length=d[LENGTH]))
            if y:
                if x:
                    earlier.add((x,y))
                j+=1
            else:
                if training:
                    persistent.update(earlier)
                earlier.clear()
                j=0
                row+=1
            x=y
        assert not earlier and not x
    credit=Counter()
    with (run/"credit.bin").open("rb") as f:
        table=block(f,4)
        for address in table[0::4]:
            if address&7==4:
                credit["binding_addresses"]+=1
                credit["without_transition"]+=bool(address&(32<<9))
    return dict(credit=credit,transitions=len(persistent),groups=stats,examples=examples)


def completions(base,folder,scored):
    vocab=load(base/"tape/vocab.json")
    vocab[0]="<END>"
    def spell(x):
        return vocab[x] if x>=0 else None
    traces=DEC.iter_unpack((folder/"learned-free.bin.trace").read_bytes())
    result=[]
    for item in original.lines(folder/"learned-free.jsonl"):
        steps=[next(traces) for _ in range(item["emitted_units"]+(item["status"]!="cycle"))]
        if item["row"] in scored["free"]["learned"]["exact_rows"] and (
                not item["prompt"].lstrip().startswith("=") or any(c.isalnum() for c in item["generated"])):
            result.append(dict(**item,proposals=[list(map(spell,d[:6])) for d in steps]))
    assert next(traces,None) is None
    return result


def collect(base,root,old,audit,out):
    run,folder=root/"run",root/"eval"
    trained,previous,lock=validate(base,run,old,audit)
    scored=load(folder/"validation.json")
    assert scored["inputs"]==lock
    replay=load(root/"replay.json")
    assert replay["reader"]==digest(HERE/"replay_choices.py") and replay["common"]==digest(PARENT/"reconstruct.py")
    assert replay["validation"]==digest(folder/"validation.json")
    assert scored["forced"]["scores"]["cut"]==previous["forced"]["scores"]["cut"]
    for n,h in scored["recordings"].items():
        assert digest(folder/n)==h
    scripts=[HERE/n for n in ("fit.py","attention.cpp","PLAN.md","measure.py","replay_choices.py",
                               "generate.py","collect_attention.py")]
    hashes=sources(scripts+[PARENT/"results.json"])
    evidence=visibility(base,run,folder)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"results.json",dict(training=trained,validation=scored,reconstruction=replay,visibility=evidence,
                                 completions=completions(base,folder,scored),sources=hashes))
    files=[ROOT/n for n in hashes]
    files.extend(p for d in (run,folder) for p in sorted(d.rglob("*")) if p.is_file())
    archive(out,"wikitext2-attention",files+[root/"replay.json",out/"results.json"])
    print(evidence)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=6:
        sys.exit("python -IB collect_attention.py CONSEQUENCES ATTENTION PLASTICITY ORIGINAL_AUDIT NEW_OUT")
    collect(*map(Path,sys.argv[1:]))
