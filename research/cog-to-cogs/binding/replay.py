"""Cross-check sealed interventions without loading any collector or model."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
import subprocess as sp
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t
import math_replay
import minutes
import name_scores
import numerics
import order

LOCKS = {
    **t.LOCKS,
    "binding-focus":order.LOCK,
    "binding-readout":"70f8faa6dbf4caa027f3b7719ba6924e004bc6c2a771989ab6e265fafcba3e13",
    "binding-relay":"b5807be9e6dfb14415d99a936d3d36e48ed39cfffc62cc30034fe589a30535b0",
    "binding-state":"e8f356f18dad1e1e06946d0e16fc16a320ad0ba15977f0c4d1e4e7047eea0829",
    "binding-mentions":"4cfd12f14262352bd9cc1237f8c52d14d38bb861432a389439eb541bccddb3c9",
    "binding-redirect":"8e9eac2e812d32919d2e9a6b33ffcc2d1f1efd7472e81894285d79e648c92d61",
    "binding-writes":"5536a6088036c5d2d7b5e85bb18e6c462cdea15d936e2b8c6062c57721153662",
    "binding-boundary":"8ab9497fca7fe3924d1e80518cbc4bc994d565c5b7872dd85c3a84bd8eb53f98",
    "binding-receivers":"1060e80946ffb2b4a9042e58cab44e0040c5723f7096a3d20a2b8f04de29705a",
    "binding-interactions":"3710d63fedb57210f73084ca8bf8bc9194dca7ab7ebbadc261eda46622e9a161",
    "binding-repetition":"13fc3ce2092b6e8d893cc083738a7a45f04d71c92552a625f8bc0e9e00e05cca",
    "binding-one_key":"4f8ace816f3533cc5107b9b1db8b21474582303fb1be44071549bfa6e1f3daf7",
    "binding-tables":"5226246982e6735ad0730be1b2c5e52f4be9a22e36b943bd58a63098a6be9a5d",
    "binding-exponents":"77a348606a4f95dca1037ad6cbaaaf4c0f82a041278a4fc5bc29db2565ce38cd",
    "binding-tail":"b945ae05f05d6193caf56ee46d8af927fea2f1e01c2656150681c652350446fa",
    "binding-formation":"fe0d599017473045bb16c0f6c2eafd58e5333e90b948541460fad43fd9755c7e",
    "binding-ribbon":"2858bb0af85f5bb5d9bedd39c9dc0b81c03a82823680c6119263b1577313934b",
    "binding-rounding":"6937c7504d8bd684ddb7575356b82b53e411f5da67b12967f7347fefca295138",
}
GEN = "LFM2-350M-Q4_0.gguf"
MODEL = "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796"
VOCABULARY = "a2e7aafa3d7577eb5467f45391b01dd52995aa3065ebe7e574d4f82de86abf26"
PIECES = "f4124c47a7921b14df34fb003be2dc3ab5c574f72d5d1f315c7a6068f4a2dd4f"
# Output field, main and sanitizer record counts. The decision sanitizer
# also runs independent substitutions, unlike the later subset controls.
FIELDS = {"main":(7,2752,124), "paths":(4,4544,142), "origin":(2,1344,42),
          "routes":(3,2560,80), "echo":(7,1472,46), "readout":(5,6144,192),
          "relay":(4,5376,160), "state":(3,5504,172), "mentions":(3,2176,68),
          "redirect":(3,4312,16), "writes":(2,3264,102), "boundary":(2,6232,152),
          "receivers":(2,4264,104), "interactions":(2,1804,44)}


def folder(name):
    return t.RAW/("binding" if name=="main" else "binding-"+name)


def read(name,san=False):
    filename = ("san" if name=="main" else name+"-san") if san else name
    return list(map(json.loads,(folder(name)/(filename+".jsonl")).read_bytes().splitlines()))


def check_locks():
    main = t.load(folder("main")/"freeze.json")
    assert main["model"]==MODEL and main["llama"]=="2cce9fddb7064da34bf69a8539cebd8032713011"
    baseline = {k:v for k,v in main["build"].items() if k.endswith(".dylib") or k==GEN}
    assert len(baseline)==7 and baseline[GEN]==MODEL
    for name,h in LOCKS.items():
        p = t.RAW/name
        assert t.sha(p/"records.lock")==h,name
        assert t.load(p/"records.lock")=={str(x.relative_to(p)):t.sha(x) for x in p.rglob("*")
                                          if x.is_file() and x!=p/"records.lock"}
        meta = t.load(p/"freeze.json")
        assert all(meta["build"][k]==v for k,v in baseline.items())
        base = t.RAW/"transfer-source/research/cog-to-cogs/binding" if name=="binding-fresh" else HERE
        for k,v in meta["source"].items():
            digest = t.sha(base/k)
            # The focus and repetition runs predate the current reader.
            # In a checkout, verify those exact inputs from the evidence ZIP.
            # An extracted archive already contains them at their old paths.
            if name in ("binding-focus", "binding-repetition") and digest != v and \
                    k in ("../../memory/facts.c", "../../memory/relations.h"):
                with ZipFile(t.RAW/"binding-evidence.zip") as archive:
                    data = archive.read("moltar-binding/research/memory/"+Path(k).name)
                digest = sha256(data).hexdigest()
            assert digest==v,(name,k)
        if name in ("binding-ribbon","binding-rounding","binding-tables","binding-exponents","binding-tail"):
            builds = t.load(t.RAW/"transfer-final/freeze.json")["build"]
            assert all(meta["build"][k]==v for k,v in builds.items() if k.endswith(".so"))
        if name=="binding-formation":
            assert t.sha(p/"freeze.json")=="ebdc1867d74ef0f049e9d9c707881146769b3977ea8961c927f61db4ee4706e5"
            assert meta["parents"]==[LOCKS["binding-writes"],LOCKS["binding-fresh"]]
            assert all(meta["build"][k]==v for k,v in main["build"].items())
            assert meta["build"]["pieces"]==t.load(folder("fresh")/"freeze.json")["build"]["pieces"]
        if name in ("binding-ribbon","binding-rounding"):
            setup,receipt,finish = [t.load(p/(s+".json")) for s in ("setup","cleanup","finish")]
            assert setup["freeze"]==t.sha(p/"freeze.json") and finish["record"]==t.sha(p/"phone.raw")
            assert receipt["absent"] and setup["staged"]==receipt["removed"] and len(receipt["removed"])==8
            for key,digest in setup["staged"].items():
                if key=="host.bin":
                    size = 20444512 if name=="binding-ribbon" else 5494016
                    assert sha256((p/"host.raw").read_bytes()[:size]).hexdigest()==digest
                else:
                    if key=="ribbon" and name=="binding-rounding":
                        key = "phase"
                    assert digest==meta["build"][key if key==GEN else "android/bin/"+key]
            assert receipt["before"]["identity"]==["2000","devonn","34"] and not receipt["before"]["links"]
            for k in ("config","links","identity","names"):
                assert receipt["before"][k]==receipt["after"][k]
        if name in ("binding-focus","binding-fresh","binding-repetition"):
            visit, = p.glob("visit-*")
            setup = t.load(visit/"setup.json")
            receipt = t.load(visit/"cleanup.json")
            assert setup["freeze"]==t.sha(p/"freeze.json")
            assert receipt["absent"] and setup["staged"]==receipt["removed"] and len(receipt["removed"])==7
            assert all(v==meta["build"][k if k==GEN else "android/bin/"+k] for k,v in setup["staged"].items())
            assert receipt["before"]["identity"]==["2000","devonn","34"]
            assert receipt["before"]["names"]=="4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
            assert not receipt["before"]["links"]
            for k in ("config","links","identity","names"):
                assert receipt["before"][k]==receipt["after"][k]
            repeat = name=="binding-repetition"
            if repeat:
                assert meta["parent"]==order.LOCK and meta["vocab"]==VOCABULARY
                assert meta["build"]==t.load(folder("focus")/"freeze.json")["build"]
            assert (p/"san-0.jsonl").read_bytes()==(p/"host-0.jsonl").read_bytes()
            changed = []
            for j in range(50 if repeat else 25):
                item = t.load(visit/f"{j}.json")
                assert item["record"]==t.sha(p/f"phone-{j}.jsonl")
                assert item["state"]["Thermal Status"]=="0" and item["state"]["BatteryLevelLow"]=="false"
                if (p/f"phone-{j}.jsonl").read_bytes()!=(p/f"host-{j}.jsonl").read_bytes():
                    changed.append(j)
            assert changed==([1,6,7] if repeat else [])
    for x in main["rows"]:
        path = t.RAW/"challenge/host"/x["source"]
        assert t.sha(path)==x["sha"]
        assert all(t.load(path)[0][k]==x[k] for k in ("prompt","ids"))
    return main["rows"]


def tokens():
    used = set()
    for name,(column,main,san) in FIELDS.items():
        a,b = read(name),read(name,True)
        assert len(a)==main and len(b)==san
        if name=="main":
            assert a[:4]==b[:4]
        else:
            # Some binaries emit all controls first. Check multiplicity too.
            counts = Counter(map(str,a))
            assert not Counter(map(str,b))-counts
        for row in a+b:
            used.update(row[column])
    return used


def vocabulary(lab):
    assert t.sha(lab/GEN)==MODEL
    assert t.sha(lab/"pieces")==t.load(folder("fresh")/"freeze.json")["build"]["pieces"]
    result = sp.run([lab/"pieces",lab/GEN],input=" ".join(map(str,range(65536))).encode(),
                    capture_output=True,check=True)
    assert sha256(result.stdout).hexdigest()==VOCABULARY
    table = result.stdout.splitlines()
    assert len(table)==65536 and [int(row.split()[0]) for row in table]==list(range(65536))
    assert [i for i,row in enumerate(table) if row.split()[1]!=b"0"]==[2,7]
    for name in ("pieces.tsv","echo.tsv","focus.tsv","tables.tsv","continuation.tsv","exponents.tsv"):
        for i,data in t.vocab(name).items():
            assert table[i].split(b" ")[2]==data.hex().encode()
    for name in ("repetition","one_key","formation"):
        path = folder(name)/"pieces.txt"
        assert path.read_bytes()==b"".join(table[i]+b"\n" for i in sorted(name_scores.pieces(path)))
    return b"".join(table[i].replace(b" ",b"\t")+b"\n" for i in sorted(tokens()))


def decode_all(vocab):
    assert tokens()==vocab.keys()
    for name in ("pieces.tsv","echo.tsv","focus.tsv"):
        assert all(vocab[i]==data for i,data in t.vocab(name).items() if i in vocab)
    counts = [0,0]
    for name,(column,_,_) in FIELDS.items():
        for san in (False,True):
            for row in read(name,san):
                text = t.decode(row[column],vocab)
                assert text and "\0" not in text
                if name=="redirect":
                    assert text.encode().hex()==row[6]
                if name in ("echo","readout","relay","state","mentions"):
                    assert re.match(r" leaves at \d\d:\d\d\b",text),text
                counts[san]+=1
    print("decoded",counts,"main / sanitizer;",len(vocab),"used pieces")


def controls(rows):
    original = read("main")
    baseline = {}
    for i,x in enumerate(rows):
        a,b = original[2*i:2*i+2]
        assert a[:5]==[i,i,-1,0,"n"] and b[:5]==[i,i,-1,0,"r"]
        assert a[5:]==b[5:] and a[7]==x["ids"][x["cut"]:]
        baseline[i] = x["ids"][2:],a[5:7]
    crossed = {(i,q,f):(ids,z) for i,q,f,m,a,b,c,ids,z in read("echo") if m==0}
    assert len(crossed)==256
    for (i,q,f),v in crossed.items():
        assert v==crossed[i^1,1-q,1-f]
        if q==f:
            assert v==baseline[i^q]
    endpoints = {(i,f):v for (i,q,f),v in crossed.items() if not q}
    assert all(ids[:2]==[6977,963] for ids,z in endpoints.values())
    return endpoints


def effect(endpoints,observed):
    assert set(observed)==set(endpoints)
    result = []
    for first in (0,32):
        changed = transferred = damage = exact = 0
        for i in range(first,first+32):
            for f in (0,1):
                orig,opposite = (endpoints[i,g][0] for g in (f,1-f))
                ids = observed[i,f]
                if orig[:6]!=opposite[:6]:
                    changed += 1
                    transferred += ids[:6]==opposite[:6]
                else:
                    damage += ids[:6]!=orig[:6]
                exact += ids==opposite
        result.append((changed,transferred,damage,exact))
    return result


def state(endpoints,data):
    all_bits = (1<<22)-1
    masks = {a+b+c for a in (0,63) for b in (0,4032) for c in (0,all_bits-4095)}
    masks.update((-1,4,256))
    for bit in [65<<k for k in range(6)]+[1<<k for k in range(12,22)]:
        masks.update((bit,all_bits-bit))
    seen = {}
    for i,f,m,ids,z,decision,exact in data:
        assert m in masks and (i,f,m) not in seen
        assert ids[:2]==[6977,963] and ids[-1]==7 and 7 not in ids[:-1]
        target = endpoints[i,f^(m>0)]
        if m==-1:
            assert (decision,exact)==(-1,-1) and (ids,z)==target
        else:
            assert decision in (0,1) and exact in (0,1) and all(map(math.isfinite,z))
            if m in (0,all_bits):
                assert exact==decision==1
            if exact:
                assert decision and (ids,z)==target
            if decision:
                assert z==target[1]
        seen[i,f,m] = ids,decision,exact
    assert len(seen)==len(masks)*len(endpoints)
    result = {}
    for m in sorted(masks-{0,-1}):
        group = {k:seen[k+(m,)] for k in endpoints}
        stats = effect(endpoints,{k:v[0] for k,v in group.items()})
        result[m] = (tuple(sum(pair) for pair in zip(*stats)),sum(v[1] for v in group.values()),
                     sum(v[2] for v in group.values()))
        if m in (63,4032,4095,all_bits-4095,all_bits-63,all_bits,all_bits>>1,520,all_bits-520):
            print("state",m,result[m])
    positions = sum(len(ids)-1 for ids,z in endpoints.values())
    print(positions,"post-letter distributions per control;",positions*65536,"logits")
    return result


def relay(endpoints):
    early = {(i,f,p,m,h):(ids,z) for i,f,p,m,h,ids,z in read("readout")}
    steps = {(i,f,a,b):(ids,z) for i,f,a,b,ids,z in read("relay")}
    single = {(i,f,m):(ids,z) for i,f,m,ids,z,scores in read("mentions")}
    for i,f in endpoints:
        bits = 7 if i<32 else 31
        assert early[i,f,0,-1,0]==steps[i,f,-1,0]==single[i,f,-1]==single[i,f,0]==endpoints[i,f]
        assert early[i,f,1,4,0]==steps[i,f,bits,65535]
    print("per field: changed, transferred, damage, full suffix")
    for p,m,h in ((0,63,0),(1,63,0),(2,63,0),(2,32,1)):
        print("readout",p,m,h,effect(endpoints,{k:early[k+(p,m,h)][0] for k in endpoints}))
    for step,heads in ((0,65535),(1,65535),(-1,65535),(0,4096),(0,61439)):
        matches = {}
        for i,f in endpoints:
            mask = 7 if i<32 else 31
            matches[i,f] = steps[i,f,1 if step==1 else mask+step,heads][0]
        print("block 8",step,heads,effect(endpoints,matches))
    for m in (1,2,4,7,8,15):
        print("letter head",m,effect(endpoints,{k:single[k+(m,)][0] for k in endpoints}))


def mentions(rows,data):
    aggregate = Counter()
    for i,f,m,ids,z,scores in data:
        if m>=0:
            assert not scores
            continue
        assert len(scores)==115 and all(map(math.isfinite,scores))
        prompt = rows[i]["prompt"]
        last = 60 if prompt[60] in (prompt[71],prompt[79]) else 61
        letter = rows[i^f]["ids"][1]
        assert scores[71]!=scores[79] and scores[53]!=scores[last]
        assert scores.count(max(scores))==1
        pos = scores.index(max(scores))
        assert pos in (53,last,71,79,95) and prompt[pos]==letter
        assert prompt[max((71,79),key=scores.__getitem__)]==letter
        aggregate[f,"route matches"] += prompt[max((53,last),key=scores.__getitem__)]==letter
        if not f:
            x = rows[i]
            aggregate["natural",pos in (53,last),x["ids"][x["cut"]]==x["goal"]]+=1
    print("block 8 maxima",dict(aggregate))
    return aggregate


def early(rows):
    cases = t.load(folder("origin")/"freeze.json")["rows"]
    assert sorted(cases,key=lambda x:(x["field"],x["bits"]))==rows
    keys = (folder("origin")/"origin.bin").read_bytes()
    obs = {(i,m):(ids,keys[256*k:256*k+256]) for k,(i,m,ids) in enumerate(read("origin"))}
    for i,x in enumerate(cases):
        j = i^1
        assert obs[i,-1][0]==x["ids"]
        assert [k for k,(a,b) in enumerate(zip(x["prompt"],cases[j]["prompt"])) if a!=b]==[71,79]
        changed = obs[i&~1,28 if i%2 else 3]
        assert changed[0]==obs[j,-1][0] and changed[1]!=obs[j,-1][1]
    print("four vectors:",len(cases),"full transfers, all with nonidentical numeral keys")
    return obs


def writes(rows,origin,data,keys):
    """Match the two endpoints by source, before grouping by the chosen wires."""
    path = folder("writes")
    meta = t.load(path/"freeze.json")
    cases = meta["rows"]
    assert cases==t.load(folder("origin")/"freeze.json")["rows"]
    full = (1<<20)-1
    masks = {k+v+c for k in (0,63) for v in (0,4032) for c in (0,full-4095)}
    for pair in [65<<k for k in range(6)]+[1<<k for k in range(12,20)]:
        masks.update((pair,full-pair))
    masks.update(1<<k for k in range(12))
    assert len(masks)==len(meta["masks"])==48 and masks==set(meta["masks"])
    assert len(keys)==256*len(data)==256*64*51
    assert (path/"writes-san.bin").read_bytes()==keys[:102*256]
    assert read("writes",True)==data[:102]
    decision = read("main")
    observed = {}
    for n,(i,m,ids,z,match) in enumerate(data):
        base,k = divmod(n,51)
        assert i==base^(k==0) and m==([-1,-1,-2]+meta["masks"])[k]
        x = cases[i]
        key = keys[256*n:256*(n+1)]
        assert all(map(math.isfinite,struct.unpack("<128e",key)))
        assert ids and ids[-1]==7 and 7 not in ids[:-1]
        assert len(z)==2*(ids[:x["cut"]]==x["ids"][:x["cut"]]) and all(map(math.isfinite,z))
        if m<0:
            assert match==-1
            if m==-1:
                assert (ids,key)==origin[i,-1] and z==decision[2*rows.index(x)][5:7]
            else:
                assert (ids,key)==origin[i&~1,28 if i%2 else 3]
        else:
            assert match in (0,1,2,3)
            for bit,end,control in ((1,-1,0),(2,-2,full)):
                ref = observed[i,end]
                if match&bit:
                    assert (ids,z)==ref[:2]
                if m==control:
                    assert match&bit and key==ref[2]
        if k:
            observed[i,m] = ids,z,key,match
    assert len(observed)==64*50
    transmission(cases,observed)
    result = {}
    for mask in meta["masks"]:
        moved,damage,shift,equal,exact = set(),0,0,0,0
        for i,x in enumerate(cases):
            ids,z,key,match = observed[i,mask]
            y = cases[i^1]
            if x["ids"]==y["ids"]:
                damage += ids!=x["ids"]
            elif ids==y["ids"]:
                moved.add(i)
            if z:
                a,b = observed[i,-1][1]
                shift += (z[0]-z[1]-a+b)*(1 if y["goal"]==x["low"] else -1)>0
            equal += key==observed[i,-2][2]
            exact += bool(match&2)
        result[mask] = (len(moved),sum(i^1 in moved for i in moved)//2,damage,shift,equal,exact)
    print("outgoing writes: transfers, pairs, damage, margin, keys, all logits",result)
    return result


def transmission(cases,obs):
    """Post-collection tests of the convolution range and score additivity."""
    full = (1<<20)-1
    attention = 4095
    conv = full^attention
    # After block 12 the next convolution can only affect its own row
    # and two successors before the block 14 keys are formed. Block 15
    # cannot change those keys or affect the decision from this distance.
    reach = {}
    for bit,block in enumerate((3,4,6,7,9,11,13,15),12):
        mask = 1<<bit
        changes = []
        for i,x in enumerate(cases):
            for j in (0,1):
                pos = 70+x["cut"]+7*j
                part = slice(128*j,128*(j+1))
                for a,b in ((0,mask),(full,full^mask)):
                    changed = obs[i,a][2][part]!=obs[i,b][2][part]
                    if block>=13:
                        assert changed==(block==13 and pos==82)
                    if block==15:
                        assert obs[i,a]==obs[i,b]
                    changes.append(changed)
        reach[block] = sum(changes)
    print("changed numeral keys /256 by convolution",reach)

    misses,alone = [],[]
    failures = {("keys","values"):[], ("attention","convolution"):[]}
    for i,x in enumerate(cases):
        y = cases[i^1]
        def gap(m):
            a,b = obs[i,m][1]
            return (a-b)*(1 if y["goal"]==x["low"] else -1)
        for labels,(a,b) in zip(failures,((63,4032),(attention,conv))):
            summed = gap(a)+gap(b)-gap(0)
            actual = gap(a|b)
            assert summed and actual
            if (summed>0)!=(actual>0):
                failures[labels].append((i,summed,actual))
        if x["ids"]!=y["ids"]:
            if obs[i,attention][0]!=y["ids"]:
                misses.append(i)
            if obs[i,conv][0]==y["ids"]:
                alone.append(i)
    print("attention misses",misses,"convolution successes",alone,"wrong additive signs",failures)
    assert misses==[4,17,21,61] and set(alone)=={i^1 for i in misses}
    assert [len(v) for v in failures.values()]==[5,3]
    assert [i for i,_,_ in failures["attention","convolution"]]==[17,21,61]


def boundary(rows,data,operands):
    """Recover the pairs by edits to the prompts and reconstruct block 5 scores."""
    path = folder("boundary")
    meta = t.load(path/"freeze.json")
    fresh = list(t.fresh_cases(t.ledger("fresh.jsonl")))
    ordered = [j for i in range(64) if not i&4 for j in (i,i^12)]
    cases = [[rows[i]["prompt"],rows[i]["ids"]] for i in ordered]
    for j in range(0,100,4):
        for i in (j,j+2,j+1,j+3):
            cases.append([fresh[i]["prompt"],fresh[i]["out"][-1]])
    assert meta["rows"]==cases and len(cases)==len({tuple(x) for x,y in cases})==164
    all_bits = (1<<22)-1
    masks = [0,63,4032,4095,all_bits^4095,all_bits^4032,all_bits^63,all_bits,-2,2,128,130,all_bits^130]
    arms = [[m,-1,-1] for m in masks]
    for h in range(8):
        bit = 1<<h
        arms.extend([[0,bit,0],[0,255^bit,0],[0,bit,bit]])
    assert arms==meta["arms"] and len(arms)==37
    chunk = 3*4096+2*1024
    assert len(operands)==len(cases)*chunk
    assert sha256(operands).hexdigest()==t.load(path/"records.lock")["boundary.bin"]
    assert (path/"boundary-san.bin").read_bytes()==operands[:2*chunk]+operands[64*chunk:66*chunk]
    assert len(data)==6232 and read("boundary",True)==data[:76]+data[32*76:33*76]
    previous = {(i,op):(ids,z) for i,op,m,ids,z in read("routes") if (op,m) in (("n",0),("a",63))}
    observed = {}
    for n,(i,k,ids,z,match) in enumerate(data):
        pair,offset = divmod(n,76)
        side,arm = (offset,-1) if offset<2 else divmod(offset-2,37)
        assert (i,k)==(2*pair+side,arm)
        p,own = cases[i]
        assert ids[-1]==7 and not {2,7}.intersection(ids[:-1]) and len(z)==2 and all(map(math.isfinite,z))
        cut = len(own)-(5 if p[75]!=p[82] else 3)
        pos = 75 if p[75]!=p[82] else 77
        if ids[:cut]==own[:cut] and ids[cut] in (p[pos],p[pos+7]):
            assert z[0]!=z[1] and ids[cut]==p[pos+7*(z[1]>z[0])]
        if k==-1:
            assert ids==own and match==-1
        else:
            assert match in (0,1,2,3)
            if k in (0,7):
                assert match==(1 if k==0 else 2)
            for f in (0,1):
                if match&(1<<f):
                    other,scores,_ = observed[i^f,-1]
                    assert other==ids
                    if (own[0]==22531)==(ids[0]==22531):
                        assert z==scores
        if i<64 and k in (-1,8):
            x = rows[ordered[i]]
            scores = z if p[x["cut"]+70]==x["low"] else z[::-1]
            assert previous[i,"n" if k<0 else "a"]==(ids,scores)
        observed[i,k] = ids,z,match

    results = []
    for group in (range(64),range(64,164)):
        matches = [[0]*16 for _ in range(3)]
        changed = {i for i in group if cases[i][1]!=cases[i^1][1]}
        for i in group:
            p,q = cases[i][0],cases[i^1][0]
            assert [j for j in range(113) if p[j]!=q[j]] in ([53,60],[53,61])
            assert {p[53],q[53]}=={p[71],p[79]} and p[95] in (p[71],p[79])
            buf = operands[i*chunk:(i+1)*chunk]
            keys = list(struct.iter_unpack("<64e",buf[-2048:]))
            for n,query in enumerate(struct.iter_unpack("<64f",buf[:-2048])):
                pos,h = divmod(n,16)
                a,b = [math.fsum(x*y for x,y in zip(query,keys[h//2+8*s]))/8 for s in (0,1)]
                assert math.isfinite(a) and math.isfinite(b) and a!=b
                matches[pos][h] += (a>b)==(p[(71,79,95)[pos]]==p[53])
        stats = {}
        for k in range(len(arms)):
            moved = set()
            damage = aligned = shift = exact = 0
            for i in group:
                p,own = cases[i]
                donor,other = cases[i^1]
                ids,z,match = observed[i,k]
                if i in changed and ids==other:
                    moved.add(i)
                if i not in changed:
                    damage += ids!=own
                cut = len(own)-(5 if p[75]!=p[82] else 3)
                assert own[cut] in (p[75 if p[75]!=p[82] else 77],p[82 if p[75]!=p[82] else 84])
                if ids[:cut]==own[:cut]:
                    aligned += 1
                    a,b = observed[i,-1][1]
                    shift += (z[0]-z[1]-(a-b))*(1 if donor[53]==donor[95] else -1)>0
                exact += bool(match&2)
            stats[k] = (len(moved),sum(i^1 in moved for i in moved)//2,damage,aligned,shift,exact)
        assert stats[7][:3]==(len(changed),len(changed)//2,0)
        print("route boundary",len(group),len(changed),"changed;",sum(len(cases[i][1]) for i in group)*65536,
              "logits per control; matching scores",matches)
        print("transfers / pairs / damage / aligned / ordinal / exact",stats)
        results.append((stats,matches))
    return results


def receiver_choice(p,own,ids,z):
    """Check the two logged logits only at a common prefix and a candidate sample."""
    assert len(ids)>1 and ids[-1]==7 and not {2,7}.intersection(ids[:-1])
    assert len(z)==2 and all(map(math.isfinite,z))
    pos = 75 if p[75]!=p[82] else 77
    cut = len(own)-(5 if pos==75 else 3)
    assert own[cut] in (p[pos],p[pos+7])
    if ids[:cut]!=own[:cut]:
        return False
    if ids[cut] in (p[pos],p[pos+7]):
        assert z[0]!=z[1] and ids[cut]==p[pos+7*(z[1]>z[0])]
    return True


def receivers(data):
    """Recount the shared-key intervention and the separate natural endpoints."""
    path = folder("receivers")
    cfg = t.load(path/"freeze.json")
    assert cfg["parent"]==LOCKS["binding-boundary"]
    rows = t.load(folder("boundary")/"freeze.json")["rows"]
    assert rows==cfg["rows"]
    mask = cfg["masks"]
    assert mask==[0,255,31,224,111,144,15,96,1,2,3,4,5,8,16,32,64,128,254,251,223,127,256,257]
    ref = {(i,k):(ids,z) for i,k,ids,z,_ in read("boundary") if k in (-1,16)}
    assert len(data)==4264 and read("receivers",True)==data[:52]+data[32*52:33*52]
    observed = {}
    checked = 0
    for n,(i,k,ids,z,flags,count) in enumerate(data):
        pair,slot = divmod(n,52)
        side,idx = (slot,-1) if slot<2 else divmod(slot-2,25)
        assert i==2*pair+side and k==(-1 if idx==-1 else ([-2]+mask)[idx])
        receiver_choice(*rows[i],ids,z)
        assert count==(2*len(ids[:-1]) if 0<k<255 else 0)
        checked += count
        if k<0:
            assert flags==-1 and (ids,z)==ref[i,-1 if k==-1 else 16]
        else:
            assert flags=={0:1,255:2}.get(k,0)
            if flags:
                assert (ids,z)==ref[i,-1 if flags==1 else 16]
        observed[i,k] = ids,z,flags
    assert checked==58972
    print("receiver reconstructions",checked,"heads",checked*64,"coordinates")
    result = []
    vocab = {**t.vocab("pieces.tsv"),**t.vocab("interventions.tsv")}
    for g in (range(64),range(64,164)):
        answer = {i:t.parse(rows[i][0],vocab)[:2] for i in g}
        stats = {}
        for k in (-1,-2,*mask):
            changed = [set(),set()]
            disrupted = [set(),set()]
            good = set()
            aligned = shifts = exact = 0
            for i in g:
                p,own = rows[i]
                ids,z,flags = observed[i,k]
                for j,other in enumerate((ref[i,16][0],rows[i^1][1])):
                    if other==own and ids!=own:
                        disrupted[j].add(i)
                    if other!=own and ids==other:
                        changed[j].add(i)
                text = t.decode(ids,vocab)
                match = re.fullmatch(r"(?:Bus )?([A-Z]) (?:leaves|departs) at (\d\d:\d\d)\.",text)
                if match and match.groups()==answer[i]:
                    good.add(i)
                if receiver_choice(p,own,ids,z):
                    aligned += 1
                    a,b = ref[i,-1][1]
                    shifts += (z[0]-z[1]-(a-b))*(1 if p[95]==rows[i^1][0][53] else -1)>0
                exact += k==-2 or flags==2
            if k==-1:
                baseline = good
            stats[k] = (len(changed[0]),len(disrupted[0]),len(changed[1]),
                        sum(i^1 in changed[1] for i in changed[1])//2,len(disrupted[1]),aligned,shifts,
                        exact,len(good),len(good-baseline),len(baseline-good))
        assert stats[0]==stats[-1] and stats[255]==stats[-2]
        interaction = []
        for a,b in ((31,224),(111,144),(256,257)):
            alone = both = aligned = additive_errors = 0
            for i in g:
                p,own = rows[i]
                new = observed[i,255][0]
                if new!=own:
                    alone += all(observed[i,k][0]!=new for k in (a,b))
                    both += all(observed[i,k][0]==own for k in (a,b))
                if all(receiver_choice(p,own,*observed[i,k][:2]) for k in (a,b,255)):
                    aligned += 1
                    def gap(k):
                        u,v = observed[i,k][1]
                        return u-v
                    predicted = gap(a)+gap(b)-gap(0)
                    assert predicted and gap(255)
                    additive_errors += predicted*gap(255)<0
            interaction.append((a,b,alone,both,aligned,additive_errors))
        print("neither matched / both original / aligned / wrong additive signs",interaction)
        assert interaction[0][2:]==((8,8,61,6) if g.start==0 else (17,12,93,10))
        print("key transfer/damage, route transfer/pairs/damage, aligned/shifts, exact key, correct/gains/losses",stats)
        result.append(stats)
    return result


def expansion(margins):
    """Recover the sum through each order of interaction with integer-scaled logits."""
    ratios = [x.as_integer_ratio() for pair in margins for x in pair]
    assert len(ratios)==32
    unit = max(d for n,d in ratios)
    exact = [n*(unit//d) for n,d in ratios]
    values = [x-y for x,y in zip(exact[::2],exact[1::2])]
    effects = values.copy()
    for bit in (1,2,4,8):
        for j in range(16):
            if j&bit:
                effects[j] -= effects[j^bit]
    for j,v in enumerate(values):
        assert sum(effects[k] for k in range(16) if k&j==k)==v
    order = [sum(x for j,x in enumerate(effects) if bin(j).count("1")==n) for n in range(5)]
    return [sum(order[:n+1]) for n in range(5)],unit


def interactions(data):
    root = folder("interactions")
    meta = t.load(root/"freeze.json")
    parent = t.load(folder("receivers")/"freeze.json")
    assert meta["parent"]==LOCKS["binding-receivers"] and meta["rows"]==parent["rows"]
    assert meta["build"]==parent["build"]
    launch = t.load(root/"launch.json")
    assert launch["freeze"]==t.sha(root/"freeze.json") and launch["launched"]==0
    for k in ("unlaunched.log","unlaunched.jsonl"):
        assert launch["empty"][k]==t.sha(root/k)==sha256(b"").hexdigest()
    assert launch["links"]=={"interactions"+suffix:meta["build"]["receivers"+suffix] for suffix in ("","-san")}
    groups = (1,4,32,255^1^4^32)
    mask = [sum(v for k,v in enumerate(groups) if m>>k&1) for m in range(16)]
    added = sorted(set(mask)-set(parent["masks"]))
    assert meta["masks"]==[0,255,*added] and len(added)==7
    previous = {(i,k):row for i,k,*row in read("receivers")}
    assert len(data)==1804 and read("interactions",True)==data[:22]+data[704:726]
    checks = 0
    for j,(i,k,ids,z,flag,count) in enumerate(data):
        case,slot = divmod(j,22)
        side,op = (slot,-1) if slot<2 else divmod(slot-2,10)
        assert i==case*2+side and k==(-1 if op<0 else [-2,0,255,*added][op])
        receiver_choice(*meta["rows"][i],ids,z)
        if k in added:
            assert flag==0 and count==2*(len(ids)-1)
            previous[i,k] = [ids,z,flag,count]
            checks += count
        else:
            assert previous[i,k]==[ids,z,flag,count]
    assert checks==20564
    print("interaction checks",checks,"decoder heads")
    summary = []
    for sample in (range(64),range(64,164)):
        smallest = Counter()
        wrong = [0]*5
        transfers = [0]*16
        damage = [0]*16
        lost = aligned = fourth = 0
        for i in sample:
            prompt,own = meta["rows"][i]
            obs = [previous[i,k] for k in mask]
            changed = own!=obs[-1][0]
            matched = {k for k,(ids,*_) in enumerate(obs) if ids==obs[-1][0]}
            for k in range(16):
                transfers[k] += changed and k in matched
                damage[k] += not changed and k not in matched
            if changed:
                smallest[min(bin(k).count("1") for k in matched)] += 1
                lost += any((k|bit) not in matched for k in matched for bit in (1,2,4,8))
            if all(receiver_choice(prompt,own,ids,z) for ids,z,*_ in obs):
                aligned += 1
                totals,_ = expansion([o[1] for o in obs])
                assert totals[-1]
                fourth += totals[-1]!=totals[-2]
                for j,val in enumerate(totals):
                    wrong[j] += val*totals[-1]<=0
        print("subset transfers/damage",dict(zip(mask,zip(transfers,damage))))
        print("minimum groups / lost match / aligned / nonzero fourth / sign errors",dict(smallest),lost,aligned,fourth,wrong)
        summary.append((dict(smallest),lost,aligned,fourth,wrong,transfers[7],damage[7]))
    return summary


def redirect(rows,data,pieces):
    """Derive the treated positions and outcomes from the recorded prompt IDs."""
    historical = [(x["prompt"],x["ids"]) for x in rows]
    fresh = [(x["prompt"],x["out"][-1]) for x in t.fresh_cases(t.ledger("fresh.jsonl"))]
    focus = [(x[3],x[4]) for x in order.ledger()[:400]]
    old = {i:s for i,f,m,ids,z,s in read("mentions") if not f and m==-1}
    decisions = read("main")
    it = iter(data)
    outcomes = {}
    for i,(prompt,natural) in enumerate(historical+fresh+focus):
        q = len(prompt)-18
        first = 71 if i<164 or (i-164)%4<2 else 56
        table = (first,first+8)
        route = [j for j in range(52,q) if j not in table and prompt[j] in (prompt[first],prompt[first+8])]
        assert len(route)==2*(len(prompt)==113)
        letter = pieces[prompt[q]].strip().decode()
        k = first+4 if prompt[q]==prompt[first] else first+11
        answer = b"".join(pieces[x] for x in prompt[k:k+3]).decode()
        assert re.fullmatch(r"\d\d:\d\d",answer)
        for arm in range(-1,5+len(route)):
            ix,a,pos,ids,z,scores,text = next(it)
            assert (ix,a)==(i,arm)
            if arm==-1:
                assert ids==natural and pos==-1
                if i<64:
                    assert scores==old[i]
                    logits = decisions[2*i][5:7]
                    assert z[:2]==(logits if prompt[70+rows[i]["cut"]]==rows[i]["low"] else logits[::-1])
                assert len(scores)==len(prompt)+1+(ids[0]==22531) and all(map(math.isfinite,scores))
                positions = [-1,*sorted(table,key=lambda j:-scores[j]),q,scores.index(max(scores)),
                             *sorted(route,key=lambda j:prompt[j]!=prompt[q])]
                control = ids,z,text
            else:
                assert not scores and pos==positions[arm]
                if not arm:
                    assert (ids,z,text)==control
            surface = t.decode(ids,pieces)
            assert surface.encode().hex()==text
            match = re.fullmatch(r"(?:Bus )?([A-Z]) (?:leaves|departs) at (\d\d:\d\d)\.",surface)
            outcomes[i,arm] = bool(match and match.groups()==(letter,answer))
    assert not list(it)
    result = []
    for start,stop,step in [(0,64,1),(64,164,1),*((j,564,4) for j in range(164,168))]:
        group = range(start,stop,step)
        base = {i for i in group if outcomes[i,-1]}
        changed = {i for i in group if outcomes[i,1]}
        def other(i):
            return i^18 if i<64 else i^1 if i<164 else 164+((i-164)^4)
        result.append((len(base),len(changed),len(changed-base),len(base-changed),
                       sum(other(i) in changed for i in changed)//2))
    print("forced timetable: base / treated / gains / losses / treated pairs",result)
    return result


def run():
    rows = check_locks()
    assert t.sha(HERE/"interventions.tsv")==PIECES
    decode_all(t.vocab("interventions.tsv"))
    t.raw()
    order.raw()
    t.summarize(t.ledger("fresh.jsonl"))
    order.check(order.ledger())
    origin = early(rows)
    writes(rows,origin,read("writes"),(folder("writes")/"writes.bin").read_bytes())
    boundary(rows,read("boundary"),(folder("boundary")/"boundary.bin").read_bytes())
    receivers(read("receivers"))
    interactions(read("interactions"))
    minutes.run()
    name_scores.run()
    numerics.run()
    math_replay.run()
    endpoints = controls(rows)
    state(endpoints,read("state"))
    relay(endpoints)
    mentions(rows,read("mentions"))
    pieces = {**t.vocab("echo.tsv"),**t.vocab("pieces.tsv"),**t.vocab("focus.tsv"),
              **t.vocab("interventions.tsv")}
    redirect(rows,read("redirect"),pieces)


if __name__=="__main__":
    assert __debug__ and len(sys.argv) in (1,2)
    run()
    if len(sys.argv)==2:
        assert vocabulary(Path(sys.argv[1]))==(HERE/"interventions.tsv").read_bytes()
        print("All 65,536 vocabulary entries rechecked")
