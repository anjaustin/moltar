"""Measure all fixed readouts with the original WikiText validation protocol."""
from collections import Counter, defaultdict
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter_ns

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import ARMS, HERE, PARENT, verify
from score import DECISION as PREVIOUS, original, inputs
from stream import digest, load, records, save

DEC=struct.Struct("<12i")
LOCAL,MATCH,GAP,AFTER,BINDING,CHOICE,SOURCE,AGE,LENGTH,POSITION,DEPTH,CONTESTS=range(12)


def infer(base,run,mode,src,result,arm):
    assert not result.exists() and not Path(str(result)+".trace").exists()
    start=perf_counter_ns()
    subprocess.run([run/"attention",mode,base/"run",run,src,result,str(ARMS[arm])],check=True)
    return perf_counter_ns()-start


def validate(base,run,old,audit):
    trained=verify(base,run)
    before=load(base/"eval/validation.json")
    assert digest(base/"eval/validation.json")==load(PARENT/"results.json")["reconstruction"]["validation"]
    assert inputs(base/"run",old,audit)==before["inputs"]
    for name,sha in before["recordings"].items():
        assert digest(base/"eval"/name)==sha
    return trained,before,dict(reader=digest(Path(__file__)),parent=digest(base/"eval/validation.json"),
                               sealed=digest(run/"sealed.json"),previous=before["inputs"])


def grade(base,out,rows,prompts,vocab,words,sep,train):
    def show(x):
        return words[x].decode() if x>0 else "<END>" if not x else None
    raw=memoryview((base/"tape/train.bin").read_bytes()).cast("I")
    transitions=set(zip(raw,raw[1:]))
    tapes={n:DEC.iter_unpack((out/f"{n}-forced.bin").read_bytes()) for n in ARMS}
    previous=PREVIOUS.iter_unpack((base/"eval/full-forced.bin").read_bytes())
    scores=defaultdict(lambda:defaultdict(Counter))
    paired,groups=defaultdict(Counter),defaultdict(Counter)
    first={n:{} for n in ARMS}
    examples={}
    for row,text in enumerate(rows,1):
        h=[]
        novel=text not in train and not text.lstrip().startswith(b"=")
        for j,w in enumerate((*(text.split(sep) if text else []),None)):
            ref=next(previous)
            ds={n:next(t) for n,t in tapes.items()}
            d=ds["learned"]
            for n,t in ds.items():
                assert (t[LOCAL],t[GAP],t[SOURCE],t[AGE])==(ref[4],ref[6],ref[7],ref[8])
                assert (t[BINDING],t[LENGTH],t[POSITION])==(d[BINDING],d[LENGTH],d[POSITION])
            assert ds["cut"][CHOICE]==ref[4]
            assert d[MATCH]==ds["no_gap"][MATCH] and d[AFTER]==ds["no_binding"][CHOICE]
            if d[LENGTH]:
                k=d[POSITION]-1
                assert h[k]==d[BINDING] and k>=d[LENGTH]
                assert h[k-d[LENGTH]:k]==h[-d[LENGTH]:] and -1 not in h[-d[LENGTH]:]
            y=vocab.get(w,-1)
            kind="end" if w is None else "text" if w.strip() else "whitespace_or_empty"
            for n,t in ds.items():
                for label in ("all",kind):
                    original.score(scores[n][label],t[CHOICE],y)
                if row in prompts and prompts[row][1]==j:
                    first[n][row]=t[CHOICE]
            if kind=="text":
                for n,t in ds.items():
                    if n!="learned":
                        original.compare(paired[n],d[CHOICE],t[CHOICE],y)
                original.compare(paired["previous_full"],d[CHOICE],ref[-1],y)
                if novel and any(c.isalpha() for c in w.decode()):
                    original.compare(groups["new_body_with_letters"],d[CHOICE],d[LOCAL],y)
                for label,a,b in (("match",MATCH,LOCAL),("gap",AFTER,MATCH),("binding",CHOICE,AFTER)):
                    if d[a]==d[b]:
                        continue
                    original.compare(groups[label],d[a],d[b],y)
                    if label=="gap" and d[AGE]>=87:
                        original.compare(groups["gap_outside_local"],d[a],d[b],y)
                    if label=="binding" and (h[-1],d[a]) not in transitions:
                        original.compare(groups["binding_absent_from_training"],d[a],d[b],y)
                        if y>=0 and y in (d[a],d[b]):
                            key="new_edge_gain" if y==d[a] else "new_edge_loss"
                            examples.setdefault(key,dict(row=row,position=j,probe=show(h[-1]),
                                held=show(d[a]),incumbent=show(d[b]),actual=show(y),
                                earlier_position=d[POSITION]-1,match_length=d[LENGTH]))
                if (row,j) in ((159,122),(203,109),(1730,223),(3007,41)):
                    examples[f"{row}:{j}"]=dict(local=show(d[LOCAL]),match=show(d[MATCH]),
                        gap=show(d[GAP]),after_gap=show(d[AFTER]),episode=show(d[BINDING]),
                        answer=show(d[CHOICE]),actual=show(y),previous=show(ref[-1]))
            h.append(y)
    assert next(previous,None) is None and all(next(t,None) is None for t in tapes.values())
    assert sum(groups[n]["net"] for n in ("match","gap","binding"))==paired["cut"]["net"]
    for name in ARMS:
        if name!="learned":
            assert paired[name]["net"]==scores["learned"]["text"]["correct"]-scores[name]["text"]["correct"]
    return dict(scores=scores,learned_versus=paired,stages=groups,examples=examples),first


def free(out,audit,rows,prompts,words,sep,train,first,name):
    result=original.free_scores(out,audit,rows,prompts,words,sep,train,first,name)
    tape=DEC.iter_unpack((out/f"{name}-free.bin.trace").read_bytes())
    c,endings=Counter(),Counter()
    with (out/f"{name}-free.bin").open("rb") as f:
        for row,(prefix,n) in prompts.items():
            status,entry,generated=original.free_response(f)
            body=not prefix.lstrip().startswith(b"=")
            c["body"]+=body
            text=b"".join(sep+words[x] for x in generated)
            exact=status=="end" and prefix+text==rows[row-1]
            c["exact_body"]+=body and exact
            c["exact_alphanumeric"]+=exact and any(ch.isalnum() for ch in text.decode())
            if status=="end" and len(generated)>=8:
                endings[generated[-8:]]+=1
            changed=False
            for j,y in enumerate(generated if status=="cycle" else (*generated,0 if status=="end" else -1)):
                d=next(tape)
                assert d[CHOICE]==y
                if d[POSITION]:
                    assert d[POSITION]<=n and prefix.split(sep)[d[POSITION]-1]==words[d[BINDING]]
                if d[AGE]:
                    assert 1<=n+j-d[AGE]<=n
                if j and d[CHOICE]!=d[LOCAL]:
                    c["later_changes"]+=1
                    if d[CHOICE]!=d[AFTER] or d[AFTER]!=d[MATCH] or d[DEPTH]>j:
                        changed=True
                        c["later_changes_with_prompt"]+=1
            c["responses_with_later_prompt_change"]+=changed
    assert next(tape,None) is None
    result.update(detail=c,common_last_eight=[(sep.join(words[x] for x in key).decode(),n)
                                              for key,n in endings.most_common(5)])
    return result


def run(data,base,old,audit,root):
    folder,out=root/"run",root/"eval"
    trained,prior,lock=validate(base,folder,old,audit)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"lock.json",lock)
    sep=bytes.fromhex(load(base/"tape/prepared.json")["separator"])
    rows,prompts,words,vocab=original.prepare(data,base/"tape",out,sep)
    for n in ("forced.bin","free.bin"):
        assert digest(out/n)==prior["recordings"][n]
    elapsed={}
    for n in ARMS:
        for m in ("forced","free"):
            elapsed[n+"-"+m]=infer(base,folder,m,out/(m+".bin"),out/f"{n}-{m}.bin",n)
        print("Recorded",n,flush=True)
    assert digest(out/"cut-free.bin")==prior["recordings"]["cut-free.bin"]
    train=set(records(data,"train"))
    forced,first=grade(base,out,rows,prompts,vocab,words,sep,train)
    assert forced["scores"]["cut"]==prior["forced"]["scores"]["cut"]
    runs={n:free(out,audit,rows,prompts,words,sep,train,first[n],n) for n in ARMS}
    assert validate(base,folder,old,audit)==(trained,prior,lock)
    result=dict(inputs=lock,elapsed_ns=elapsed,rows=len(rows),prompts=len(prompts),forced=forced,free=runs,
                recordings={p.name:digest(p) for p in out.iterdir()})
    save(out/"validation.json",result)
    print("Correct",{n:c["text"]["correct"] for n,c in forced["scores"].items()})
    print("Learned versus",dict(forced["learned_versus"]))
    print("Stages",dict(forced["stages"]))
    for n,r in runs.items():
        print(n,r["status"],r["detail"],r["counts"]["longest"])
    print("Saved",digest(out/"validation.json"))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=6:
        sys.exit("python -IB measure.py DATASET CONSEQUENCES PLASTICITY ORIGINAL_AUDIT ATTENTION")
    run(*map(Path,sys.argv[1:]))
