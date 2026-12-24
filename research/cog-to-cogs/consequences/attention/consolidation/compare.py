"""Pass the new credit records through the unchanged attention reader and scorer."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from consolidate import ATTENTION, HERE, verify
from measure import ARMS, DEC, CHOICE, AFTER, grade, free, infer, original, validate
from stream import digest, load, records, save


def inputs(base,first,root,old,audit):
    _,_,previous=validate(base,first/"run",old,audit)
    verify(base,first,root/"run")
    before=load(first/"eval/validation.json")
    assert previous==before["inputs"]
    assert digest(first/"eval/validation.json")==load(ATTENTION/"results.json")["reconstruction"]["validation"]
    for n,h in before["recordings"].items():
        assert digest(first/"eval"/n)==h
    return dict(reader=digest(Path(__file__)),parent=previous,previous=digest(first/"eval/validation.json"),
                sealed=digest(root/"run/sealed.json"))


def score(data,base,first,root,old,audit):
    lock=inputs(base,first,root,old,audit)
    out=root/"eval"
    out.mkdir(parents=True,exist_ok=False)
    save(out/"lock.json",lock)
    sep=bytes.fromhex(load(base/"tape/prepared.json")["separator"])
    rows,prompts,words,vocab=original.prepare(data,base/"tape",out,sep)
    elapsed={}
    for m in ("forced","free"):
        src=out/(m+".bin")
        assert digest(src)==digest(first/"eval"/src.name)
        for n in ARMS:
            path=out/f"{n}-{m}.bin"
            elapsed[n+"-"+m]=infer(base,root/"run",m,src,path,n)
            if n in ("cut","no_binding","unconditional"):
                assert digest(path)==digest(first/"eval"/path.name)
                assert digest(Path(str(path)+".trace"))==digest(first/"eval"/(path.name+".trace"))
    train=set(records(data,"train"))
    forced,choices=grade(base,out,rows,prompts,vocab,words,sep,train)
    runs={k:free(out,audit,rows,prompts,words,sep,train,choices[k],k) for k in ARMS}
    paired=Counter()
    def decisions(folder):
        return DEC.iter_unpack((folder/"eval/learned-forced.bin").read_bytes())
    for y,d,p in zip(memoryview((out/"forced.bin").read_bytes()).cast("i"),
                     decisions(root),decisions(first),strict=True):
        assert d[:CHOICE]==p[:CHOICE] and d[CHOICE+1:]==p[CHOICE+1:]
        if y<0 or (y and words[y].strip()):
            original.compare(paired,d[CHOICE],p[CHOICE],y)
    assert paired["net"]==forced["scores"]["learned"]["text"]["correct"]-load(
        first/"eval/validation.json")["forced"]["scores"]["learned"]["text"]["correct"]
    assert lock==inputs(base,first,root,old,audit)
    result=dict(inputs=lock,elapsed_ns=elapsed,rows=len(rows),prompts=len(prompts),forced=forced,
                free=runs,against_immediate=paired,recordings={p.name:digest(p) for p in out.iterdir()})
    save(out/"validation.json",result)
    print("Correct",{n:c["text"]["correct"] for n,c in forced["scores"].items()})
    print("Against immediate",paired,"local",forced["learned_versus"]["cut"])
    print("Stages",dict(forced["stages"]))
    print("Free",runs["learned"]["status"],runs["learned"]["detail"],digest(out/"validation.json"))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=7:
        sys.exit("python -IB compare.py DATASET CONSEQUENCES ATTENTION CONSOLIDATION PLASTICITY ORIGINAL_AUDIT")
    score(*map(Path,sys.argv[1:]))
