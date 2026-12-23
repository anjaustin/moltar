"""Compare the two machines' arithmetic at a fixed prompt and row."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ribbon as r

BASE = r.OUT
OUT = r.RAW/"binding-phase"
LOCK = "2858bb0af85f5bb5d9bedd39c9dc0b81c03a82823680c6119263b1577313934b"
P,W,R = 112,1024,71
TILES = 4*(80+80+5+5+64)
PARTS = {"q0":4*P*W,"q":4*P*W,"k0":2*P*W,"k":2*P*W,"keys":P*W,
         "values":P*W,"out":4*P*W,"packed":P*32*34,"detail":16*TILES}
SIZE = P*32*12+2*sum(PARTS.values())+4*65536*4


def inputs():
    assert r.sha(BASE/"records.lock")==LOCK
    assert all(r.sha(BASE/k)==h for k,h in r.load(BASE/"records.lock").items())
    meta = r.load(BASE/"freeze.json")
    assert all(meta[k]==v for k,v in r.inputs().items())
    files = ("phase.c","phase.py","PHASE.md","ribbon.py","read.c","../../../build/cog-to-cogs/natural/device.py")
    return dict(parent=LOCK,prompt=meta["prompt"],source={k:r.sha(HERE/k) for k in files})


def build(lab):
    earlier = r.load(BASE/"freeze.json")["build"]
    paths = {k:v for k,v in earlier.items() if "ribbon" not in k}
    assert len(paths)==12 and all(r.sha(lab/k)==v for k,v in paths.items())
    return {**paths,**{k:r.sha(lab/k) for k in ("phase","phase-san","android/bin/phase")}}


def parse(buf):
    start = 0
    def part(n):
        nonlocal start
        start += n
        assert start<=len(buf)
        return buf[start-n:start]
    angles = part(P*32*12)
    a,b = [{k:part(n) for k,n in PARTS.items()} for _ in range(2)]
    logits = [part(4*65536) for _ in range(4)]
    assert start==SIZE
    return angles,[a,b],logits,list(map(json.loads,buf[start:].splitlines()))


def compare(a,b,stride):
    assert len(a)==len(b) and len(a)%stride==0
    return [j for j in range(len(a)//stride) if a[j*stride:(j+1)*stride]!=b[j*stride:(j+1)*stride]]


def host(lab,tag,payload,ref=None):
    args = [lab/("phase-san" if tag=="san" else "phase"),lab/r.GEN]
    if ref:
        args.append(ref)
    with (OUT/(tag+".raw")).open("xb") as dst,(lab/("phase-"+tag+".log")).open("xb") as log:
        sp.run(args,input=payload,stdout=dst,stderr=log,check=True)
    return (OUT/(tag+".raw")).read_bytes()


def baseline(buf,key):
    parsed = parse(buf)
    _,obs,prior = r.parse((BASE/(key+".raw")).read_bytes())
    assert parsed[2]==[x[-1][1] for x in obs]
    assert parsed[3][0]==[-1,1,prior[0][2],prior[0][1]]
    return parsed


def collect(lab,meta,serial):
    payload = (" ".join(map(str,meta["prompt"]))+"\n").encode()
    san = host(lab,"san",payload)
    buf = host(lab,"host",payload)
    assert san==buf
    assert len(baseline(buf,"host")[3])==1
    print("All original host logits and sanitizer bytes match",flush=True)
    # Reuse the original guarded handset runner. Its executable name is
    # fixed; give it a separate staging tree containing the new program.
    stage = lab/"phase-stage"
    stage.mkdir(mode=0o700)
    (stage/"android/bin").mkdir(parents=True)
    assert not (lab/"owner.json").exists()
    staged = {}
    for k in [r.GEN,*("android/bin/"+x for x in r.PHONE)]:
        src = k.replace("ribbon","phase")
        os.link(lab/src,stage/k)
        staged[k] = meta["build"][src]
    r.write(stage/"ribbon-host.bin",buf[:SIZE])
    r.OUT = OUT
    try:
        phone = r.handset(stage,serial,payload,dict(build=staged))
    finally:
        r.OUT = BASE
    baseline(phone,"phone")
    ref = lab/"phase-phone.bin"
    r.write(ref,phone[:SIZE])
    host(lab,"cross",payload,ref)


def check(meta):
    base = (OUT/"host.raw").read_bytes()
    assert base==(OUT/"san.raw").read_bytes()
    a = baseline((OUT/"cross.raw").read_bytes(),"host")
    b = baseline((OUT/"phone.raw").read_bytes(),"phone")
    assert baseline(base,"host")==(*a[:3],a[3][:1])
    receipt,setup,end = [r.load(OUT/k) for k in ("cleanup.json","setup.json","finish.json")]
    assert setup["freeze"]==r.sha(OUT/"freeze.json") and end["record"]==r.sha(OUT/"phone.raw")
    assert receipt["absent"] and receipt["removed"]==setup["staged"]=={
        "host.bin":sha256(base[:SIZE]).hexdigest(),r.GEN:meta["build"][r.GEN],
        **{k:meta["build"]["android/bin/"+k.replace("ribbon","phase")] for k in r.PHONE}}
    old = receipt["before"]
    assert old["identity"]==["2000","devonn","34"] and old["names"]==r.LISTING and not old["links"]
    assert all(old[k]==receipt["after"][k] for k in ("names","links","identity","config"))
    assert all(x["state"]["Thermal Status"]=="0" and x["state"]["BatteryLevelLow"]=="false" for x in (setup,end))
    theta = compare(a[0],b[0],4)
    print("theta, cos, sin differences",[sum(j%3==i for j in theta) for i in range(3)])
    for layer,x,y in zip((2,5),a[1],b[1]):
        print("block",layer)
        for k in PARTS:
            n = 2 if k in ("keys","values") else 34 if k=="packed" else 4
            indexes = compare(x[k],y[k],n)
            print(k,len(indexes),indexes[:5])
            if k in ("q","k"):
                h = [struct.pack("<%de"%(len(z[k])//4),*memoryview(z[k]).cast("f")) for z in (x,y)]
                if k=="k":
                    assert h==[x["keys"],y["keys"]]
                indexes = compare(*h,2)
                print(k,"binary16",len(indexes),indexes[:6])
        for z in (x,y):
            out = b"".join(z["detail"][(j+1)*TILES-256:(j+1)*TILES] for j in range(16))
            print("tile replay unequal",len(compare(out,z["out"][4*W*R:4*W*(R+1)],4)))
        for start,stop in ((0,80),(80,160),(160,165),(165,170),(170,234)):
            print(start,[(j,k-start) for j in range(16) for k in range(start,stop)
                         if x["detail"][j*TILES+k*4:j*TILES+k*4+4]!=y["detail"][j*TILES+k*4:j*TILES+k*4+4]][:12])
    arms = list(range(-1,28))
    for g in compare(x["packed"],y["packed"],34):
        pos,block = divmod(g,32)
        if pos==R:
            arms.append(100+block)
            arms.extend(1000+block*32+j for j in compare(x["out"][128*g:128*g+128],y["out"][128*g:128*g+128],4))
    for name,receiver,donor in (("host",a,b),("phone",b,a)):
        print(name,len(arms),"arms")
        assert [v[0] for v in receiver[3]]==arms
        full = []
        for arm,flag,z,ids in receiver[3]:
            assert flag in (0,1,2) and ids[-1]==7 and not {2,7}.intersection(ids[:-1])
            assert len(z)==2 and all(0<=j<65536 for j in ids)
            if flag:
                assert z==(receiver if flag==1 else donor)[3][0][2]
                assert ids[:4]==(receiver if flag==1 else donor)[3][0][3][:4]
            if arm==0:
                assert flag==1 and ids==receiver[3][0][3]
            if ids==donor[3][0][3]:
                full.append(arm)
        print("four exact donor arrays",[v[0] for v in receiver[3] if v[1]&2])
        print("donor word",[v[0] for v in receiver[3] if v[3][:4]==donor[3][0][3][:4]])
        print("complete donor",full)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        cfg["build"] = build(lab)
    if action=="freeze":
        OUT.mkdir()
        r.save(OUT/"freeze.json",dict(cfg,utc=datetime.now(timezone.utc).isoformat()))
        print(r.sha(OUT/"freeze.json"))
    else:
        meta = r.load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action=="run":
            collect(lab,meta,args[1])
            assert build(lab)==meta["build"] and inputs()["source"]==meta["source"]
            r.save(OUT/"records.lock",{p.name:r.sha(p) for p in OUT.iterdir()})
        else:
            assert action=="check"
        print(r.sha(OUT/"records.lock"))
        assert r.load(OUT/"records.lock")=={p.name:r.sha(p) for p in OUT.iterdir() if p.name!="records.lock"}
        check(meta)
