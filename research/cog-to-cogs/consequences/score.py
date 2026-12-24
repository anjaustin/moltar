"""Use the original scorer and prompts. All four clocks share a sealed checkpoint."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter_ns

sys.path.insert(0,str(Path(__file__).resolve().parent))
from build import ARMS, HERE, LOCAL, verify
from stream import FILES, digest, load, records, save
import evaluate as original

DECISION = struct.Struct("<16i")
FREQUENCY, OBSERVED, PRIOR_BASE, PRIOR, LOCAL_CHOICE, GATE = range(6)
GAP, SOURCE, AGE, CONTACT, PATH, LENGTH, EXTERNAL, SUGGESTED, PRESENT, CHOICE = range(6,16)


def run_reader(run, mode, source, result, name):
    assert not result.exists() and not Path(str(result)+".trace").exists()
    start = perf_counter_ns()
    subprocess.run([run/"fabric",mode,source,run,result,str(ARMS[name])],check=True)
    return perf_counter_ns()-start


def inputs(run, old, audit):
    published = load(LOCAL/"results.json")
    reference = old/"eval/feedback-forced.bin"
    assert digest(reference)==published["validation"]["recordings"][reference.name]
    assert digest(LOCAL/"evaluate.py")==published["validation"]["inputs"]["reader"]
    baseline = original.inputs(old/"run",audit)
    assert baseline==published["validation"]["inputs"]
    return dict(reader=digest(HERE/"score.py"),validation=FILES["validation"][1],
                sealed=digest(run/"sealed.json"),reference=digest(reference),original=baseline)


def grade(rows, prompts, vocab, sep, train, old, out):
    tapes = {n:DECISION.iter_unpack((out/f"{n}-forced.bin").read_bytes()) for n in ARMS}
    reference = original.FORECAST.iter_unpack((old/"eval/feedback-forced.bin").read_bytes())
    scores = defaultdict(lambda:defaultdict(Counter))
    paired = defaultdict(Counter)
    first = {n:{} for n in ARMS}
    strata = defaultdict(Counter)
    examples = {}
    for i,text in enumerate(rows,1):
        parts = text.split(sep) if text else []
        novel_body = text not in train and not text.lstrip().startswith(b"=")
        history = []
        for j,w in enumerate((*parts,None)):
            y = vocab.get(w,-1)
            kind = "end" if w is None else "text" if w.strip() else "whitespace_or_empty"
            local = next(reference)
            trace = {k:next(it) for k,it in tapes.items()}
            d = trace["full"]
            assert all(t[:6]==local and t[6:10]==d[6:10] for t in trace.values())
            assert trace["cut"][CHOICE]==local[LOCAL_CHOICE]
            if d[CONTACT]:
                assert d[AGE]>=2 and history[-1-d[AGE]]==d[SOURCE]
            if d[PATH]:
                assert d[LENGTH]>=3 and d[EXTERNAL] and d[CHOICE]==d[SUGGESTED]
            guess = {k:t[CHOICE] for k,t in trace.items()}
            for name,p in guess.items():
                original.score(scores[name]["all"],p,y)
                original.score(scores[name][kind],p,y)
                if i in prompts and j==prompts[i][1]:
                    first[name][i]=p
            if kind=="text":
                for a,b in (("full","cut"),("sequence","cut"),("gap","cut"),
                            ("full","sequence"),("full","gap")):
                    original.compare(paired[a+"_vs_"+b],guess[a],guess[b],y)
                labels = []
                if novel_body and any(c.isalpha() for c in w.decode()):
                    labels.append("new_body_with_letters")
                if d[CONTACT]:
                    labels.append("armed")
                    if d[AGE]>=87:
                        labels.append("outside_previous_87")
                if d[PATH]:
                    labels.append("review")
                    if d[CONTACT]:
                        labels.append("review_with_contact")
                for label in labels:
                    c = strata[label]
                    c["total"]+=1
                    for n,p in guess.items():
                        c[n]+=p>=0 and p==y
                if guess["full"]!=guess["cut"] and y>=0 and y in (guess["full"],guess["cut"]):
                    route="review" if d[PATH] else "gap"
                    tag=route+("_gain" if y==guess["full"] else "_loss")
                    examples.setdefault(tag,dict(row=i,position=j,actual=y,predictions=guess,
                                                 age=d[AGE],depth=d[LENGTH]))
            history.append(y)
    assert next(reference,None) is None and all(next(v,None) is None for v in tapes.values())
    assert scores["cut"]==load(LOCAL/"results.json")["validation"]["forced"]["scores"]["feedback"]
    for k,c in paired.items():
        a,b=k.split("_vs_")
        assert c["net"]==scores[a]["text"]["correct"]-scores[b]["text"]["correct"]
    return dict(scores=scores,paired=paired,groups=strata,examples=examples),first


def free(out, audit, rows, prompts, words, sep, train, first, name):
    result = original.free_scores(out,audit,rows,prompts,words,sep,train,first,name)
    trace = DECISION.iter_unpack((out/f"{name}-free.bin.trace").read_bytes())
    c, endings = Counter(),Counter()
    with (out/f"{name}-free.bin").open("rb") as f:
        for row,(prefix,n) in prompts.items():
            status,entry,emitted = original.free_response(f)
            expected = rows[row-1][len(prefix):]
            generated = b"".join(sep+words[x] for x in emitted)
            body = not prefix.lstrip().startswith(b"=")
            c["body"]+=body
            c["exact_body"]+=body and status=="end" and generated==expected
            c["exact_alphanumeric"]+=status=="end" and generated==expected and any(t.isalnum() for t in generated.decode())
            if status=="end" and len(emitted)>=8:
                endings[tuple(emitted[-8:])]+=1
            changed=False
            steps = emitted if status=="cycle" else (*emitted,0 if status=="end" else -1)
            for j,p in enumerate(steps):
                d=next(trace)
                assert d[CHOICE]==p
                if j:
                    assert d[PRIOR]==d[PRIOR_BASE]==-1 and d[LOCAL_CHOICE]==d[OBSERVED]
                if d[CONTACT]:
                    assert j<d[AGE]+1 and d[AGE]<n+j
                if d[PATH]:
                    assert bool(d[EXTERNAL])==(d[LENGTH]>j)
                if j and d[CHOICE]!=d[LOCAL_CHOICE]:
                    c["later_changes"]+=1
                    if (d[PATH] and d[EXTERNAL] and ARMS[name]&1) or (d[CONTACT] and ARMS[name]&2 and not (d[PATH] and ARMS[name]&1)):
                        c["later_changes_from_observed_launch"]+=1
                        changed=True
            c["responses_with_later_observed_change"]+=changed
    assert next(trace,None) is None
    result["detail"]=c
    result["common_last_eight"]=[(sep.join(words[x] for x in v).decode(),count)
                                 for v,count in endings.most_common(5)]
    return result


def main(data, base, old, audit, out):
    tape,run = base/"tape",base/"run"
    frozen = verify(tape,run)
    lock = inputs(run,old,audit)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"lock.json",lock)
    sep=bytes.fromhex(frozen["tape"]["separator"])
    rows,prompts,words,vocab=original.prepare(data,tape,out,sep)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {f"{n}-{m}":pool.submit(run_reader,run,m,out/(m+".bin"),out/f"{n}-{m}.bin",n)
                for n in ARMS for m in ("forced","free")}
        elapsed={k:job.result() for k,job in jobs.items()}
    training=set(records(data,"train"))
    forced,first = grade(rows,prompts,vocab,sep,training,old,out)
    free_runs = {k:free(out,audit,rows,prompts,words,sep,training,first[k],k) for k in ARMS}
    assert verify(tape,run)==frozen and inputs(run,old,audit)==lock
    result = dict(inputs=lock,elapsed_ns=elapsed,rows=len(rows),prompts=len(prompts),
                  forced=forced,free=free_runs,recordings={p.name:digest(p) for p in out.iterdir()})
    save(out/"validation.json",result)
    print("Nonblank",{k:t["text"] for k,t in forced["scores"].items()})
    print("Paired",dict(forced["paired"]))
    for k,r in free_runs.items():
        print(k,r["status"],r["counts"],r["detail"],r["common_last_eight"][:1])
    print("Saved",digest(out/"validation.json"))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=6:
        sys.exit("python -IB score.py DATASET EXPERIMENT PREVIOUS_EXPERIMENT ORIGINAL_AUDIT NEW_OUT")
    main(*map(Path,sys.argv[1:]))
