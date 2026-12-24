"""Score two sealed learners on the original WikiText-2 validation task."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ARMS, verify
from stream import FILES, HERE, WIKI, digest, load, records, save, write

ABSENT = 2**32-1
FORECAST = struct.Struct("<iiiiiI")
HEADER = struct.Struct("<IQQ")


def ids(text, vocab, separator):
    return [vocab.get(w, ABSENT) for w in text.split(separator)] if text else []


def prepare(directory, tape, out, separator):
    words = [None]+[w.encode() for w in load(tape/"vocab.json")[1:]]
    vocab = {w:i for i,w in enumerate(words)}
    assert len(vocab) == len(words)
    rows = records(directory,"validation")
    prompts = {}
    with (out/"forced.bin").open("xb") as forced, (out/"free.bin").open("xb") as free:
        for i, text in enumerate(rows,1):
            write(forced, (*ids(text,vocab,separator), 0))
            m = list(re.finditer(rb"\S+",text))
            if len(m) > 8:
                prefix = text[:m[7].end()]
                prompt = ids(prefix,vocab,separator)
                write(free, (*prompt,0))
                prompts[i] = prefix,len(prompt)
    return rows, prompts, words, vocab


def infer(run, out, name, mode):
    start = perf_counter_ns()
    path = out/f"{name}-{mode}.bin"
    assert not path.exists()
    subprocess.run([run/"fabric",mode,out/f"{mode}.bin",run/name,path],check=True)
    return perf_counter_ns()-start


def inputs(run, baseline):
    report = WIKI/"redteam/results.json"
    assert digest(report) == "a06ac8edd02463199d8dd39de0a2867ca55111fcee136355ddd37f49f2dfe99b"
    audit = load(report)["measurements"]
    pins = {}
    for folder, name in (("decisions","alternatives.jsonl"),("generation","free.jsonl")):
        pins[name] = digest(baseline/folder/name)
        assert pins[name] == audit[folder]["recordings"][name]
    return dict(sealed=digest(run/"sealed.json"), validation=FILES["validation"][1],
                baseline=pins, audit=digest(report), reader=digest(Path(__file__)))


def score(c, p, y):
    hit = p>=0 and p==y
    c["total"] += 1
    c["correct"] += hit
    c["unseen_target"] += y<0
    c["missing"] += p==-1
    c["conflict"] += p==-2
    c["wrong"] += p>=0 and not hit


def compare(c, p, q, y):
    a,b = p>=0 and p==y, q>=0 and q==y
    c["total"] += 1
    c["changed"] += p!=q
    c["gains"] += a and not b
    c["losses"] += b and not a
    c["net"] += int(a)-int(b)


def lines(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def forced_scores(out, baseline, rows, prompts, vocab, separator, training):
    recordings = {name:FORECAST.iter_unpack((out/f"{name}-forced.bin").read_bytes()) for name in ARMS}
    scores = defaultdict(lambda:defaultdict(Counter))
    paired, groups, examples = defaultdict(Counter), defaultdict(Counter), {}
    predictions = {n:{} for n in ARMS}
    prior = lines(baseline/"decisions/alternatives.jsonl")
    for i,(text,(j,cases)) in enumerate(zip(rows,prior,strict=True),1):
        assert i==j
        parts = text.split(separator) if text else []
        duplicate = text in training
        heading = text.lstrip().startswith(b"=")
        for pos, (w,case) in enumerate(zip((*parts,None),cases,strict=True)):
            y = vocab.get(w,-1)
            assert case[0] == y
            kind = "end" if w is None else "text" if w.strip() else "whitespace_or_empty"
            guesses = {"frequency":case[1],"order":case[5]}
            for name, tape in recordings.items():
                base, observed, prior_base, expected, chosen, gate = next(tape)
                assert base == guesses["frequency"]
                assert chosen in (observed,expected)
                guesses[name] = chosen
                guesses[name+"_observed"] = observed
                guesses[name+"_prior"] = expected
                if i in prompts and pos == prompts[i][1]:
                    predictions[name][i] = chosen
            for arm,p in guesses.items():
                for label in ("all",kind):
                    score(scores[arm][label],p,y)
            if kind!="text":
                continue
            for name in ARMS:
                for other in ("frequency","order",name+"_observed"):
                    compare(paired[name+"_vs_"+other], guesses[name],guesses[other],y)
            p,q = guesses["feedback"],guesses["open"]
            compare(paired["feedback_vs_open"],p,q,y)
            for alt in ("open","order","frequency","feedback_observed"):
                r = guesses[alt]
                if p!=r and y>=0 and y in (p,r):
                    key = ("gain_vs_" if p==y else "loss_vs_")+alt
                    examples.setdefault(key,dict(row=i,position=pos,chosen=p,other=r,actual=y))
            labels = ["duplicate" if duplicate else "new_record",
                      "heading" if heading else "body"]
            if not duplicate and not heading and any(c.isalpha() for c in w.decode()):
                labels.append("new_body_with_letters")
            if y<0:
                labels.append("unknown_target")
            if guesses["frequency"]<0:
                labels.append("unknown_input")
            if guesses["feedback_observed"]!=guesses["feedback_prior"]:
                labels.append("different_proposals")
            for label in labels:
                c=groups[label]
                c["total"] += 1
                for arm,guess in guesses.items():
                    c[arm] += guess>=0 and guess==y
    for r in recordings.values():
        assert next(r,None) is None
    assert scores["order"] == load(WIKI/"validation.json")["next_unit"]
    for arm, tables in scores.items():
        for s in tables.values():
            assert s["total"] == sum(s[k] for k in ("correct","missing","conflict","wrong"))
    for name,c in paired.items():
        a,b=name.split("_vs_")
        assert c["net"] == scores[a]["text"]["correct"]-scores[b]["text"]["correct"]
    return dict(scores=scores,paired=paired,groups=groups,examples=examples), predictions


def free_response(f):
    status, entry, n = HEADER.unpack(f.read(HEADER.size))
    emitted = struct.unpack(f"<{n}I",f.read(4*n))
    assert status in range(3) and (entry<n if status==2 else entry==0)
    return ("end","missing","cycle")[status], entry, emitted


def free_scores(out, baseline, rows, prompts, words, separator, training, first, name):
    totals, status_counts, changes, cycles = Counter(),Counter(),Counter(),Counter()
    distinct, samples, exact = set(), [], []
    original = lines(baseline/"generation/free.jsonl")
    with (out/f"{name}-free.bin").open("rb") as f, (out/f"{name}-free.jsonl").open("x") as raw:
        for (i,(prefix,_)),old in zip(prompts.items(),original,strict=True):
            assert old["row"]==i and old["prompt"].encode()==prefix
            status,entry,emitted=free_response(f)
            assert first[i]==(emitted[0] if emitted else 0 if status=="end" else -1)
            text=rows[i-1]
            suffix=b"".join(separator+words[x] for x in emitted)
            target=text[len(prefix):]
            s=suffix.decode()
            totals["prompts"]+=1
            status_counts[status]+=1
            changes[old["status"]+"_to_"+status]+=1
            totals["emitted"]+=len(emitted)
            totals["nonempty"]+=bool(emitted)
            totals["longest"]=max(totals["longest"],len(emitted))
            totals["correct_first"]+=bool(emitted) and target.split(separator)[1]==words[emitted[0]]
            totals["exact_bytes"]+=suffix==target
            totals["exact"]+=status=="end" and suffix==target
            totals["exact_new_record"]+=status=="end" and suffix==target and text not in training
            totals["full_train_row_after_emission"]+=bool(emitted) and prefix+suffix in training
            totals["end_without_alphanumeric"]+=status=="end" and not any(c.isalnum() for c in s)
            totals["end_with_letters"]+=status=="end" and any(c.isalpha() for c in s)
            totals["end_without_text"]+=status=="end" and not s.strip()
            if emitted:
                distinct.add(emitted)
            if status=="cycle":
                loop=emitted[entry:]
                cycles[min(loop[j:]+loop[:j] for j in range(len(loop)))]+=1
            item = dict(row=i,prompt=prefix.decode(),status=status,generated=s,emitted_units=len(emitted),
                        cycle_entry=entry if status=="cycle" else None)
            print(json.dumps(item,sort_keys=True),file=raw)
            if len(samples)<3:
                samples.append(item)
            if status=="end" and suffix==target:
                exact.append(i)
        assert not f.read(1)
    totals["distinct_nonempty"]=len(distinct)
    return dict(counts=totals,status=status_counts,versus_order=changes,examples=samples,
                exact_rows=exact,distinct_cycles=len(cycles),
                top_cycles=[(separator.join(words[x] for x in loop).decode(),n)
                            for loop,n in cycles.most_common(5)])


def evaluate(directory, tape, run, baseline, out):
    frozen=verify(tape,run)
    out.mkdir(parents=True,exist_ok=False)
    lock=inputs(run,baseline)
    save(out/"inputs.json",lock)
    sep=bytes.fromhex(frozen["inputs"]["tape"]["separator"])
    rows,prompts,words,vocab=prepare(directory,tape,out,sep)
    jobs=[(n,m) for n in ARMS for m in ("forced","free")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        times={f"{n}-{m}":pool.submit(infer,run,out,n,m) for n,m in jobs}
        elapsed={k:j.result() for k,j in times.items()}
    training=set(records(directory,"train"))
    forced,first=forced_scores(out,baseline,rows,prompts,vocab,sep,training)
    free={n:free_scores(out,baseline,rows,prompts,words,sep,training,first[n],n) for n in ARMS}
    assert verify(tape,run)==frozen and inputs(run,baseline)==lock
    result=dict(inputs=lock,data=dict(rows=len(rows),bytes=sum(map(len,rows))),elapsed_ns=elapsed,
                forced=forced,free=free,recordings={p.name:digest(p) for p in out.iterdir()})
    save(out/"validation.json",result)
    print("Nonblank", {k:v["text"] for k,v in forced["scores"].items()})
    print("Paired",dict(forced["paired"]))
    print("Free", {k:(v["status"],v["counts"]) for k,v in free.items()})
    print("Saved",digest(out/"validation.json"))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=6:
        sys.exit("python -IB evaluate.py DATASET_DIR TAPE_DIR TRAINING_DIR ORIGINAL_AUDIT_DIR NEW_OUTPUT_DIR")
    evaluate(*map(Path,sys.argv[1:]))
