"""Verify the cross-device arithmetic experiments from bytes, without a model."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t
import numerics

ROT = t.RAW/"binding-tables"
EXP = t.RAW/"binding-exponents"
TAIL = t.RAW/"binding-tail"
SIZE = 3072*32*3*4
CPUS = ("host","phone")
N = 65536


def original(dev,table):
    for i in (27,118,135):
        f = t.RAW/f"binding-repetition/{dev}-{i//18}.jsonl"
        *_,prompt,ids,text = json.loads(f.read_bytes().splitlines()[i%18])
        assert t.decode(ids,table).encode().hex()==text
        yield prompt,ids
    for folder,i in (("challenge",132),("verification",50),("coverage",55),("coverage",69),
                     ("coverage",71),("transfer-final",90),("natural",1)):
        if folder in ("challenge","natural"):
            if i==132:
                x = t.load(t.RAW/f"challenge/{dev}/132-0.json")[0]
            else:
                name = "moto/12/json.json" if dev=="phone" else "study/long/1/inspect.json"
                x = t.load(t.RAW/folder/name)
            assert b"".join(table[v] for v in x["prompt"]).hex()==x["prompt_hex"]
            text = x["draft_hex"]
        else:
            x = t.load(t.RAW/f"{folder}/{dev}/{i}-stream.json")["trace"]
            text = x["draft"]
        assert t.decode(x["ids"],table).encode().hex()==text
        yield x["prompt"],x["ids"]


def receipt(root,staged,parts=2):
    meta = t.load(root/"freeze.json")
    setup,done = [t.load(root/(k+".json")) for k in ("setup","cleanup")]
    assert setup["freeze"]==t.sha(root/"freeze.json") and done["absent"]
    files = setup["staged"]
    assert files==done["removed"] and len(files)==8 and files["angles.bin"]==sha256(staged).hexdigest()
    for name,h in files.items():
        if name!="angles.bin":
            assert meta["build"][name if name.endswith(".gguf") else "android/bin/"+name]==h
    base = t.load(t.RAW/"binding-ribbon/cleanup.json")["before"]
    for k in ("identity","links","names","config"):
        assert done["before"][k]==done["after"][k]==base[k]
    for suffix in ("","-cross"):
        assert t.sha(root/f"host{suffix}.raw")==t.sha(root/f"host{suffix}-san.raw")
        for j in range(parts):
            info = t.load(root/f"phone{suffix}-{j}.json")
            assert info["record"]==t.sha(root/f"phone{suffix}-{j}.raw")
            for state in (setup["state"],info["state"],info["after"]):
                assert state["Thermal Status"]=="0" and state["BatteryLevelLow"]=="false"


def runs(root,header,parts=2):
    for cpu in CPUS:
        for swap in (False,True):
            name = cpu+("-cross" if swap else "")
            paths = [root/(name+".raw")] if cpu=="host" else [root/f"{name}-{j}.raw" for j in range(parts)]
            records = [p.read_bytes() for p in paths]
            assert all(r[:header]==records[0][:header] for r in records)
            yield (cpu,swap),records[0][:header],b"".join(r[header:] for r in records)


def read_answer(data,offset,n,cut,table):
    assert 0<cut+1<=n and offset+4*(n+N)<=len(data)
    ids = list(struct.unpack_from(f"<{n}i",data,offset))
    assert 2 not in ids and t.decode(ids,table)
    offset += n*4
    raw = data[offset:offset+4*N]
    logits = memoryview(raw).cast("f")
    assert all(map(math.isfinite,logits)) and max(range(N),key=logits.__getitem__)==ids[cut]
    return ids,raw,offset+4*N


def rotated(data,rows,cross,table):
    offset = coords = edits = rounded = 0
    answers = []
    for j,row in enumerate(rows):
        i,n,total,miss,changed,halves = struct.unpack_from("<6i",data,offset)
        assert i==j and 0<n<=3073-len(row["prompt"]) and miss==0
        assert total==6*(16+8)*64*(len(row["prompt"])+n-1)
        assert 0<=halves<=changed<=total and (halves>0 if cross else changed==0)
        ids,z,offset = read_answer(data,offset+24,n,row["cut"],table)
        answers.append((ids,z))
        coords += total
        edits += changed
        rounded += halves
    assert offset==len(data)
    return answers,(coords,edits,rounded)


def angles(a,b):
    assert len(a)==len(b)==SIZE
    data = [memoryview(k).cast("f") for k in (a,b)]
    bits = [memoryview(k).cast("I") for k in (a,b)]
    counts = [0,0]
    for i in range(3072):
        theta = float(i)
        for j in range(i*96,(i+1)*96,3):
            assert data[0][j]==data[1][j]==theta
            theta = numerics.one(theta*0.6493816375732422)
            for n in range(2):
                k = j+1+n
                assert all(-1<=arr[k]<=1 for arr in data)
                d = abs(bits[0][k]-bits[1][k])
                assert d<=1
                counts[n] += d
    assert counts==[773,1108]
    return counts


def vocab():
    assert t.sha(HERE/"tables.tsv")=="64247420f673613ee804e989dcd7acfd9df3f327f83b054f352b2a2df42b28c4"
    assert t.sha(HERE/"continuation.tsv")=="4a3e173462075b0ef33714b6822ae12045fafe909aa4a9b5b1508395fc399952"
    d = {**t.vocab("tables.tsv"),**t.vocab("continuation.tsv")}
    assert len(d)==619
    return d


def rotations():
    table = vocab()
    rows = t.load(ROT/"freeze.json")["rows"]
    assert [r["cut"] for r in rows]==[0,0,0,0,9,12,37,3,3,54]
    for dev in CPUS:
        assert list(original(dev,table))==[(r["prompt"],r[dev]) for r in rows]
    for r in rows:
        assert r["cut"]==next(j for j,(x,y) in enumerate(zip(r["host"],r["phone"])) if x!=y)
    answers,records,phase = {},{},{}
    for k,raw,data in runs(ROT,SIZE):
        dev,swap = k
        assert phase.setdefault(dev,raw)==raw
        answers[k],records[k] = rotated(data,rows,swap,table)
        if not swap:
            assert [o[0] for o in answers[k]]==[r[dev] for r in rows]
            first,_,scores,_ = numerics.observed((numerics.ROTATE/(dev+".raw")).read_bytes())
            assert first.cast("B")==raw[:len(first)*4] and scores[3]==answers[k][8][1]
    receipt(ROT,phase["host"])
    print("rotation tables: cosine, sine",angles(*map(phase.get,CPUS)))
    assert set(table)=={z for r in rows for z in r["prompt"]}|{z for a in answers.values() for ids,_ in a for z in ids}
    matches = []
    for a,b in (CPUS,CPUS[::-1]):
        goals = answers[b,False]
        trial = answers[a,True]
        assert all(x[0][:r["cut"]]==y[0][:r["cut"]] for r,x,y in zip(rows,trial,goals))
        assert [i for i,(x,y) in enumerate(zip(trial,goals)) if x[1]!=y[1]]==[5]
        assert trial[5]==answers[a,False][5]
        misses = [i for i,(x,y) in enumerate(zip(trial,goals)) if x[0]!=y[0]]
        assert misses==([5,9] if a=="host" else [5])
        matches.append((9,10-len(misses)))
    x,y = answers["host",True][9][0],answers["phone",False][9][0]
    assert x[:129]==y[:129] and (x[129],y[129],len(x),len(y))==(968,810,815,886)
    assert sum(v[0] for v in records.values())==83155968
    print("coordinates / changed floats / changed halves",records,"score and full reply matches",matches)
    return rows,answers


def events(data,rows,table):
    offset = 0
    result = []
    for i,r in enumerate(rows):
        fields = struct.unpack_from("<12i",data,offset)
        j,n,rots,miss,layers,coords,wrong,changes,count,absent,edits,half = fields
        p,cut = len(r["prompt"]),r["cut"]
        assert j==i and rots==9216*(p+n-1) and layers==6*(cut+1)
        assert not (miss or absent or wrong) and coords==6144*(p+cut)
        assert 0<=changes<=coords and 0<=edits<=count and half==0
        ids,z,offset = read_answer(data,offset+48,n,cut,table)
        raw = data[offset:offset+count*8]
        offset += len(raw)
        assert len(raw)==count*8
        # One decoder event per visible token per head. Prompt tile
        # maxima and the first key of each decoder read start at -inf.
        prompt = count-96*sum(range(p+1,p+cut+1))
        assert prompt==(18450,10605)[i]
        args = memoryview(raw).cast("f")[::2]
        assert sum(x==-math.inf for x in args[:prompt])==96*p
        start = prompt
        for width in range(p+1,p+cut+1):
            end = start+96*width
            assert all(x==-math.inf for x in args[start:end:width])
            start = end
        assert start==count
        result.append((ids,z,raw,fields))
    assert offset==len(data)
    return result


def distinct(records):
    observed = {}
    for _,_,raw,h in records:
        assert h[7]==h[10]==0
        for x,y in struct.iter_unpack("<II",raw):
            assert observed.setdefault(x,y)==y
    for x,y in observed.items():
        u,v = struct.unpack("<ff",struct.pack("<II",x,y))
        assert u<=0 and 0<=v<=1 and (u==-math.inf)==(v==0)
    return observed


def exponents(rotations_result):
    base,old = rotations_result
    assert t.sha(HERE/"exponents.tsv")=="a1d41d4172bcbfd6d7b77b16ba637054a3b73c3a9ae4cc0a26c22a3cbc63739d"
    table = {**vocab(),**t.vocab("exponents.tsv")}
    meta = t.load(EXP/"freeze.json")
    rows = meta["rows"]
    assert meta["parent"]==t.sha(ROT/"records.lock")
    assert meta["header"]==meta["build"]["rotations.h"]==sha256(
        (HERE/"tables.c").read_bytes().split(b"static void sample(")[0]).hexdigest()
    assert meta["build"]["rotation.bin"]==sha256((ROT/"phone-0.raw").read_bytes()[:SIZE]).hexdigest()
    assert rows==[dict(base[i],host=old["host",True][i][0],cut=k) for i,k in ((5,12),(9,129))]
    obs = {k:events(data,rows,table) for k,_,data in runs(EXP,0)}
    common = set(table)-set(vocab())
    assert common=={v for answers in obs.values() for ids,*_ in answers for v in ids}-set(vocab())
    maps = [distinct(obs[cpu,False]) for cpu in CPUS]
    assert list(map(len,maps))==[535445,536054]
    a,b = maps
    both = a.keys()&b.keys()
    assert len(both)==500444 and sum(abs(a[k]-b[k]) for k in both)==sum(a[k]!=b[k] for k in both)==3171
    receipt(EXP,b"".join(sorted(struct.pack("<II",k,v) for k,v in a.items())))
    for cpu,opposite in (CPUS,CPUS[::-1]):
        for j,row in enumerate(rows):
            natural = obs[cpu,False][j]
            target = obs[opposite,False][j]
            result = obs[cpu,True][j]
            assert natural[0]==row[cpu]
            if not j:
                assert natural[1]==old[cpu,False][5][1]
            assert result[1:3]==target[1:3] and result[0][:row["cut"]+1]==target[0][:row["cut"]+1]
            if j and cpu=="phone":
                assert len(result[0])==864 and result[0][:415]==target[0][:415]
                assert (result[0][415],target[0][415])==(916,730)
            else:
                assert result[0]==target[0]
            print(cpu,row["label"],"changed factors, coordinates",result[3][10],result[3][7],
                  "all scores match; complete answer",result[0]==target[0])
    print("common scalar arguments",len(both),"different results",3171)
    return obs


def long_reply(data,table):
    fields = struct.unpack_from("<14i",data)
    n,rot,miss,heads,split,orders,ambiguous,changed,total,size,absent,edits,half,wrong = fields
    assert n in (815,886) and rot==(n+80)*9216 and heads==(n+80)*96
    assert split==(n+80-256)*96 and orders==1
    assert miss==ambiguous==absent==half==wrong==0
    assert total==10605+96*sum(range(82,81+n))+4*split
    assert 0<=changed<=heads*64 and 0<=edits<=total
    pos = 56+4*n
    ids = list(struct.unpack_from(f"<{n}i",data,56))
    assert 2 not in ids and t.decode(ids,table)
    scores = []
    for j in (54,129,415):
        z = data[pos:pos+4*N]
        pos += 4*N
        a = memoryview(z).cast("f")
        assert len(a)==N and all(map(math.isfinite,a)) and max(range(N),key=a.__getitem__)==ids[j]
        scores.append(z)
    raw = data[pos:]
    assert len(raw)==12*size
    words = memoryview(raw).cast("I")
    assert min(words[2::3])>0 and sum(words[2::3])==total
    return ids,scores,raw,fields


def tail(parent):
    meta = t.load(TAIL/"freeze.json")
    assert meta["parent"]==t.sha(EXP/"records.lock")
    assert meta["rows"]==[dict(t.load(EXP/"freeze.json")["rows"][1],cut=415)]
    src = (HERE/"exponents.c").read_bytes()
    tiles = src[src.index(b"static float weight("):src.index(b"static bool attention(")]
    assert sha256(tiles).hexdigest()==meta["build"]["tiles.h"]
    for k in ("rotations.h","rotation.bin"):
        assert meta["build"][k]==t.load(EXP/"freeze.json")["build"][k]
    table = vocab()
    obs = {k:long_reply(data,table) for k,_,data in runs(TAIL,0,1)}
    # The staged input contains no sample, logit or frequency count.
    staged = bytearray(obs["host",False][2])
    memoryview(staged).cast("I")[2::3] = memoryview(bytes(len(staged)//3)).cast("I")
    receipt(TAIL,staged,1)
    for cpu,other in (CPUS,CPUS[::-1]):
        ids,scores,raw,h = obs[cpu,False]
        assert h[7]==h[11]==0 and ids==parent[cpu,False][1][0]
        assert scores[0]==obs[other,False][1][0] and scores[1]==parent[cpu,False][1][1]
        assert obs[other,True][:3]==(ids,scores,raw)
        assert len(set(memoryview(raw).cast("I")[::3]))==h[9]
        old = memoryview(parent[cpu,False][1][2]).cast("I")
        prefix = list(dict.fromkeys(zip(old[::2],old[1::2])))
        u = memoryview(raw).cast("I")
        assert prefix==list(zip(u[:3*len(prefix):3],u[1:3*len(prefix):3]))
        v = memoryview(scores[2]).cast("f")
        print(cpu,"through EOG",len(ids),"scalar calls / distinct",h[8:10],"416 margin",v[730]-v[916])
    assert sum(v[3][3] for v in obs.values())*64==22867968
    return obs


def run():
    return tail(exponents(rotations()))


if __name__=="__main__":
    assert __debug__
    run()
