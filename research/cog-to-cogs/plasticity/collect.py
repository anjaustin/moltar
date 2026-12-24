"""Reconcile the WikiText receipts and preserve both runs in a new archive."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import struct
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import FORECAST, inputs
from replay import Bank, NONE, RESET, block, rules
from stream import HERE, ROOT, digest, load, save, sources
from train import ARMS, verify


def divergence(base):
    """First training choice that differed; earlier visits to the same bridge."""
    vocab = load(base/"tape/vocab.json")
    vocab[0] = "<END>"
    vocab.append("<missing>")
    raw = (base/"tape/train.bin").read_bytes()
    tapes = [(base/"run"/arm/"commitments.bin").read_bytes() for arm in ARMS]
    def stream():
        return zip(struct.iter_unpack("<I",raw),*(FORECAST.iter_unpack(x) for x in tapes),strict=True)
    changed = 0
    for (y,),a,b in stream():
        changed += a[4]!=b[4]
    i,j,previous = 1,0,None
    history = {}
    for (y,),a,b in stream():
        if previous is not None:
            history.setdefault(previous,[]).append(dict(
                row=i, position=j, target=vocab[y], observed=vocab[a[1]], prior=vocab[a[3]],
                feedback=vocab[a[4]], open=vocab[b[4]], boards=[a[5],b[5]]))
        if a[4]!=b[4]:
            assert previous is not None and a[:4]==b[:4]
            return dict(changed=changed, first_bridge=[vocab[x] for x in previous],
                        visits=history[previous])
        previous = (y,a[4]) if y else None
        i,j = (i,j+1) if y else (i+1,0)
    raise AssertionError("No divergent training choices")


def contributions(base):
    """Stratify paired changes without feeding any labels back to the reader."""
    vocab = load(base/"tape/vocab.json")
    raw = (base/"eval/forced.bin").read_bytes()
    tapes = [FORECAST.iter_unpack((base/f"eval/{arm}-forced.bin").read_bytes()) for arm in ARMS]
    counts = {k:Counter() for k in ("same_proposals","different_proposals")}
    for (y,),a,b in zip(struct.iter_unpack("<i",raw),*tapes,strict=True):
        if a[4]==b[4] or y==0 or (y>0 and not vocab[y].encode().strip()):
            continue
        c = counts["same_proposals" if (a[1],a[3])==(b[1],b[3]) else "different_proposals"]
        c["changed"] += 1
        c["gains"] += y>0 and a[4]==y
        c["losses"] += y>0 and b[4]==y
    return counts


def common_ending(base, replay):
    """Locate the route producing each unit of the dominant feedback ending."""
    words = load(base/"tape/vocab.json")
    vocab = {w:i for i,w in enumerate(words)}
    item = replay["runs"]["feedback"]["validation"]["common_last_eight"]
    suffix = item["suffix"].split(" ")
    read,_ = rules(True)
    with (base/"run/feedback/model.bin").open("rb") as f:
        banks = [Bank(f),Bank(f)]
        bridge = {(a,b):s for a,b,s in struct.iter_unpack("<III",block(f,3))}
    output = [Counter() for _ in suffix]
    responses = {s["row"]:s for s in map(json.loads,(base/"eval/feedback-free.jsonl").read_bytes().splitlines())}
    labels = struct.iter_unpack("<I",(base/"eval/forced.bin").read_bytes())
    forecasts = struct.iter_unpack("<6I",(base/"eval/feedback-forced.bin").read_bytes())
    row, trace = 1,[RESET]
    for (y,),forecast in zip(labels,forecasts,strict=True):
        if y:
            trace.append((y,forecast[4]))
            continue
        response = responses.get(row)
        if response and response["status"]=="end" and response["generated"].endswith(" "+item["suffix"]):
            prefix = response["prompt"].split(" ")
            history = trace[:len(prefix)+1]
            assert [x for x,_ in history[1:]] == [vocab.get(w,NONE) for w in prefix]
            for w in response["generated"][1:].split(" ")[:-len(suffix)]:
                history.append((vocab[w],vocab[w]))
            for word,tally in zip(suffix,output,strict=True):
                side = 1-read[bridge.get(history[-1],0)]
                b = banks[side]
                k = winner = depth = 0
                for i,pair in enumerate(reversed(history),1):
                    k = b.links.get((k<<32)|pair[side])
                    if not k:
                        break
                    if i==1 or not read[b.cells[8*k+5]]:
                        winner,depth = k,i
                assert winner and b.cells[8*winner+2]==vocab[word]
                route = tuple(words[p[side]] if p[side]<len(words) else "<absent>" for p in history[-depth:])
                tally[side,route,b.cells[8*winner+3],winner]+=1
                history.append((vocab[word],vocab[word]))
        row,trace=row+1,[RESET]
    totals = {}
    for side,bank in enumerate(("observed","prior")):
        wanted = {addr for counts in output for s,_,_,addr in counts if s==side}
        if wanted:
            with (base/"run/feedback"/(bank+".bin")).open("rb") as f:
                for addr,_,count,_ in struct.iter_unpack("<4I",block(f,4)):
                    if addr in wanted:
                        totals[side,addr] = totals.get((side,addr),0)+count
    paths = []
    for word,counts in zip(suffix,output,strict=True):
        assert sum(counts.values())==item["responses"]
        (side,route,support,addr),n = counts.most_common(1)[0]
        paths.append(dict(output=word,bank=("observed","prior")[side],inputs=route,support=support,
                          total=totals[side,addr],top_route_count=n,routes=len(counts)))
    return paths


def collect(base, baseline, out):
    frozen = verify(base/"tape",base/"run")
    result = load(base/"eval/validation.json")
    assert inputs(base/"run",baseline)==result["inputs"]
    replay = load(base/"replay.json")
    assert replay["replay"]==digest(HERE/"replay.py")
    assert replay["validation"]==digest(base/"eval/validation.json")
    for name,sha in result["recordings"].items():
        assert sha==digest(base/"eval"/name)
    for name in ARMS:
        train = frozen["runs"][name]["stats"]
        audit = replay["runs"][name]
        for bank in ("observed","prior"):
            for k in ("depth","addresses","edges"):
                assert train[bank][k]==audit[bank][k]
        checks = audit["validation"]["checks"]
        assert train["bridge"]["changed"]==audit["bridge"]["changed"]
        assert checks["steps"]==result["forced"]["scores"][name]["all"]["total"]
        free = result["free"][name]["counts"]
        assert checks["responses"]==free["prompts"]
        assert checks["emitted"]==free["emitted"] and checks["exact"]==free["exact"]
    paired = contributions(base)
    for k in ("changed","gains","losses"):
        assert sum(c[k] for c in paired.values())==result["forced"]["paired"]["feedback_vs_open"][k]
    scripts = [HERE/n for n in ("evaluate.py","replay.py","collect.py","generate.py")]
    source_hashes = frozen["inputs"]["sources"] | sources(scripts)
    summary = dict(training=frozen,validation=result,reconstruction=replay,
                   training_difference=divergence(base),paired_proposals=paired,
                   dominant_ending=common_ending(base,replay),sources=source_hashes)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"results.json",summary)
    archive = out/"wikitext2-plasticity.zip"
    files = [ROOT/n for n in source_hashes]
    files.extend(f for sub in ("tape","run","eval") for f in sorted((base/sub).rglob("*")) if f.is_file())
    files.extend((base/"replay.json",out/"results.json"))
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files:
            z.write(p,p.resolve().relative_to(ROOT))
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(files)
        for n in z.namelist():
            with z.open(n) as f:
                assert file_digest(f,"sha256").hexdigest()==digest(ROOT/n)
    with (out/(archive.name+".sha256")).open("x") as f:
        print(digest(archive),archive.name,sep="  ",file=f)
    print(json.dumps(summary["training_difference"],indent=2))
    print("verified",len(files),"entries",digest(archive),archive.stat().st_size)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=4:
        sys.exit("python -IB collect.py EXPERIMENT_DIR ORIGINAL_AUDIT_DIR NEW_DIR_UNDER_REPO")
    collect(*map(Path,sys.argv[1:]))
