"""Frozen first stage: earlier attention inputs and scalar output audit."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import fsum, isfinite
from pathlib import Path
import platform
import struct
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1]/"llama.cpp"
GEN = "LFM2-350M-Q4_0.gguf"
MODEL = "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796"
ARCHIVE = "baf909306fb10c8f76cf9f7c79ca8d3755c085e3acc00197def830f0c0fc448d"
REV = "2cce9fddb7064da34bf69a8539cebd8032713011"
LAYERS = [2,5,8,10,12,14]
OPTIONS = {"tour":(31077,3979),"bus":(8459,41749)}
PAIRS = (("day_first","4","5",4),("day_final","4","5",19),("minute","20","21",8),
         ("language_first","4","switch/0-2",4),("language_final","4","switch/0-2",19),
         ("destination","20","switch/1-2",8))
FILES = ("PROTOCOL.md","projection.c","routes.c","Makefile","pathstudy.py")


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for part in iter(lambda:f.read(1048576),b""):
            h.update(part)
    return h.hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def save(file, value):
    with file.open("x",encoding="utf-8") as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def execute(argv, payload=b""):
    p = subprocess.run(argv,input=payload,capture_output=True)
    if p.returncode or b"runtime error:" in p.stderr or b"ERROR: AddressSanitizer" in p.stderr:
        raise RuntimeError((p.returncode,p.stderr[-1800:]))
    return p.stdout


def directory(file):
    """Read GGUF v3 metadata. Only called after checking the exact input digest."""
    assert sha(file)==MODEL
    with file.open("rb") as f:
        def get(fmt):
            return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
        def string():
            return f.read(get("Q")).decode(errors="replace")
        def value(t):
            if t==8:
                return string()
            if t==9:
                subtype=get("I")
                return [value(subtype) for _ in range(get("Q"))]
            return get("BbHhIif?xxQqd"[t])
        assert f.read(4)==b"GGUF" and get("I")==3
        tensors, keys=get("Q"),get("Q")
        props={string():value(get("I")) for _ in range(keys)}
        entries={}
        for _ in range(tensors):
            name=string()
            entries[name]=([get("Q") for _ in range(get("I"))],get("I"),get("Q"))
        align=props.get("general.alignment",32)
        start=(f.tell()+align-1)//align*align
    assert props["general.architecture"]=="lfm2" and props["lfm2.block_count"]==16
    assert props["lfm2.shortconv.l_cache"]==3 and props["lfm2.embedding_length"]==1024
    assert props["lfm2.attention.head_count_kv"]==[8 if i in LAYERS else 0 for i in range(16)]
    assert "output.weight" not in entries and entries["token_embd.weight"]==([1024,65536],14,0)
    assert entries["token_embd_norm.weight"][2]==65536*4*210
    for i in range(16):
        if i in LAYERS:
            assert entries[f"blk.{i}.attn_k.weight"][:2]==([1024,512],2)
            assert entries[f"blk.{i}.attn_v.weight"][:2]==([1024,512],2)
        else:
            assert entries[f"blk.{i}.shortconv.conv.weight"][:2]==([3,1024],0)
    return dict(offset=start, tensors=tensors, properties={k:v for k,v in props.items() if k.startswith("lfm2.")})


def fingerprint(lab):
    assert sys.byteorder=="little"
    assert execute(["git","-C",RUNTIME,"rev-parse","HEAD"]).decode().strip()==REV
    assert not execute(["git","-C",RUNTIME,"status","--porcelain"])
    libs={p.name:sha(p) for p in sorted((lab/"host/bin").glob("lib*")) if p.is_file() and not p.is_symlink()}
    assert any(s.startswith("libllama.") for s in libs)
    return dict(model=MODEL,rev=REV,directory=directory(lab/GEN),libraries=libs,
                tools={n:sha(lab/"bin"/n) for n in ("routes","projection","cog-layers","cog-distinction")})


def unpack(out, archive):
    assert sha(archive)==ARCHIVE
    out.mkdir(mode=0o700,parents=True)
    names=["input.txt","layers.f32","logits.f32","freeze.json","pieces.json","distinction.jsonl"]
    names.extend(f"{i}.json" for i in range(40))
    names.extend(f"switch/{j}-{i}.json" for j in range(2) for i in range(4))
    with zipfile.ZipFile(archive) as z:
        for name in names:
            dest=out/"ref"/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(z.read("moltar-manifold/build/cog-to-cogs/distinction/"+name))
        for name,h in read(out/"ref/freeze.json")["sources"].items():
            assert sha(HERE.parent/name)==h,name


def inputs(out):
    assert read(out/"ref/pieces.json")==dict(English=[3979],Welsh=[31077],Knoll=[8459,1255],Moss=[41749])
    rows=[]
    for tag,left,right,k in PAIRS:
        x,y=[read(out/"ref"/(s+".json"))[0] for s in (left,right)]
        p,q=x["prompt"],y["prompt"]
        prefix=x["ids"][:k]
        assert len(p)==len(q) and p!=q and (p+prefix)[-21:]==(q+prefix)[-21:]
        rows.append(" ".join(map(str,[len(p),k,*p,*prefix,*q,*prefix])))
    return ("\n".join(rows)+"\n").encode()


def spec(out):
    return dict(archive=ARCHIVE,ref={str(p.relative_to(out)):sha(p) for p in sorted((out/"ref").rglob("*")) if p.is_file()},
                source={n:sha(HERE/n) for n in FILES},pairs=[list(t) for t in PAIRS],
                payload=hashlib.sha256(inputs(out)).hexdigest())


def freeze(out,lab,archive):
    unpack(out,archive)
    save(out/"freeze.json",dict(utc=now(),platform=platform.platform(),python=sys.version,**spec(out),**fingerprint(lab)))
    print("Frozen",sha(out/"freeze.json"))


def check(out,lab=None):
    stamp=read(out/"freeze.json")
    assert all(stamp[k]==v for k,v in spec(out).items())
    if lab:
        assert all(stamp[k]==v for k,v in fingerprint(lab).items())
    return stamp


def projection(lab,offset,states,logits,stride,families):
    args=[lab/"bin/projection",lab/GEN,str(offset),states,logits,str(len(families)),str(stride)]
    payload="".join("%d %d\n"%OPTIONS[name] for name in families)
    return list(map(json.loads,execute(args,payload.encode()).splitlines()))


def audit_projection(result):
    assert result
    sums={k:sum(r[k] for r in result) for k in ("fused_diff","separate_diff")}
    assert min(sums.values())==0,sums
    return dict(**sums, scores=65536*len(result), winner_changes=sum(r["best"]!=r["dense_best"] for r in result),
                reversals=sum((r["a"]>r["b"])!=(r["dense_a"]>r["dense_b"]) for r in result),
                max_error=max(r["max_error"] for r in result))


def summarize(margins,winners):
    assert len(margins)==len(winners)==64
    effects=[]
    for i,layer in enumerate(LAYERS):
        bit=1<<i
        edges=[j for j in range(64) if not j&bit]
        # Weight of each incoming set among all permutations of six sites.
        terms=[(margins[j|bit]-margins[j])*[120,24,12,12,24,120][bin(j).count("1")] for j in edges]
        effects.append(dict(layer=layer,alone=margins[bit]-margins[0],last=margins[-1]-margins[63-bit],
                            mean=fsum(terms)/720,flips=sum(winners[j]!=winners[j|bit] for j in edges)))
    assert abs(fsum(t["mean"] for t in effects)-(margins[-1]-margins[0]))<1e-12
    return dict(left=margins[0],right=margins[-1],low=min(margins),high=max(margins),
                winners=dict(Counter(map(str,winners))),effects=effects)


def f32row(f,width):
    b=f.read(width*4)
    values=struct.unpack("<%df"%width,b)
    assert all(map(isfinite,values))
    return b,values


def analysis(out):
    trace=read(out/"positions.json")
    assert len(trace)==6
    info=read(out/"projection.json")
    assert len(info)==40
    result=dict(archived=audit_projection(info),pairs={})
    for name in ("layers.f32","logits.f32"):
        assert sha(out/("repeat-"+name))==sha(out/"ref"/name)
    with (out/"ref/logits.f32").open("rb") as f:
        for i,row in enumerate(info):
            _,v=f32row(f,65536)
            a,b=OPTIONS["tour" if i<20 else "bus"]
            assert (v[a],v[b],v.index(max(v)))==(row["a"],row["b"],row["best"])
    with (out/"scores.f32").open("rb") as f,(out/"final.f32").open("rb") as g:
        for (tag,li,ri,k),t in zip(PAIRS,trace):
            h=[read(out/"ref"/(s+".json"))[0] for s in (li,ri)]
            x,y=[v["prompt"] for v in h]
            edits=[j for j in range(len(x)) if x[j]!=y[j]]
            assert t["n"]==len(x)+k and t["masks"]==64
            assert len(t["changed_inputs"])==16 and t["changed_inputs"][0]==edits
            assert [d["layer"] for d in t["boundary"]]==LAYERS
            for d,l in zip(t["boundary"],LAYERS):
                assert d["limit"]==t["n"]-1-2*sum(j not in LAYERS for j in range(l+1,16))
            family="tour" if li=="4" else "bus"
            a,b=OPTIONS[family]
            margins,winners=[],[]
            for m in range(64):
                raw,logit=f32row(f,65536)
                final,_=f32row(g,1024)
                margins.append(logit[a]-logit[b])
                winners.append(logit.index(max(logit)))
                if m in (0,63):
                    side=int(m==63)
                    record=h[side]
                    if record["ids"][:k]==h[0]["ids"][:k]:
                        assert winners[-1]==record["ids"][k]
                    index=(li,ri)[side]
                    if index.isdigit() and k in (19,8):
                        with (out/"ref/logits.f32").open("rb") as old:
                            old.seek(int(index)*len(raw))
                            assert raw==old.read(len(raw))
                        with (out/"ref/layers.f32").open("rb") as old:
                            old.seek((int(index)*17+16)*len(final))
                            assert final==old.read(len(final))
            result["pairs"][tag]=dict(edits=edits,margins=margins,ids=winners,**summarize(margins,winners))
        assert not f.read(1) and not g.read(1)
    return result


def hashes(out):
    return {name:sha(out/name) for name in ("freeze.json","pairs.txt","projection.json","positions.json",
                                         "scores.f32","final.f32","repeat-logits.f32","repeat-layers.f32")}


def collect(out,lab):
    meta=check(out,lab)
    assert not (out/"pairs.txt").exists()
    (out/"pairs.txt").write_bytes(inputs(out))
    shapes=execute([lab/"bin/cog-layers",lab/GEN,out/"repeat-logits.f32",out/"repeat-layers.f32"],
                   (out/"ref/input.txt").read_bytes())
    assert json.loads(shapes)==dict(vocab=65536,width=1024,layers=16,rows=40)
    for name in ("layers.f32","logits.f32"):
        assert sha(out/("repeat-"+name))==sha(out/"ref"/name)
    values=projection(lab,meta["directory"]["offset"],out/"ref/layers.f32",out/"ref/logits.f32",
                      17,["tour"]*20+["bus"]*20)
    save(out/"projection.json",values)
    print("Scalar projection",audit_projection(values),flush=True)
    data=execute([lab/"bin/routes",lab/GEN,out/"scores.f32",out/"final.f32","64"],inputs(out))
    save(out/"positions.json",list(map(json.loads,data.splitlines())))
    check(out,lab)
    save(out/"observations.json",hashes(out))
    save(out/"results.json",analysis(out))
    replay(out)


def replay(out):
    check(out)
    assert inputs(out)==(out/"pairs.txt").read_bytes() and hashes(out)==read(out/"observations.json")
    assert analysis(out)==read(out/"results.json")
    print("PASS: archived forward pass, projection, six complete attention comparisons",sha(out/"results.json"))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","collect","replay"))
    p.add_argument("out",type=Path)
    p.add_argument("--lab",type=Path)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    if a.mode=="replay":
        replay(a.out.resolve())
    elif a.mode=="freeze":
        freeze(a.out.resolve(),a.lab.resolve(),a.archive.resolve())
    else:
        collect(a.out.resolve(),a.lab.resolve())
