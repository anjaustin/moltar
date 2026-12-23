"""Replay scalar attention exponentials at fixed Motorola rotations."""
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import tables as t

r = t.r
OUT = r.RAW/"binding-exponents"
LOCK = "5226246982e6735ad0730be1b2c5e52f4be9a22e36b943bd58a63098a6be9a5d"


def header():
    return (HERE/"tables.c").read_bytes().split(b"static void sample(",1)[0]


def inputs():
    assert r.sha(t.OUT/"records.lock")==LOCK
    assert all(r.sha(t.OUT/k)==v for k,v in r.load(t.OUT/"records.lock").items())
    parent = r.load(t.OUT/"freeze.json")
    assert all(parent[k]==v for k,v in t.inputs().items())
    ref = t.parse((t.OUT/"host-cross.raw").read_bytes(),parent["rows"],range(10))
    rows = []
    for j in (5,9):
        x = parent["rows"][j]
        a,b = ref[j][0],x["phone"]
        cut = next(i for i,(u,v) in enumerate(zip(a,b)) if u!=v)
        assert cut==(12 if j==5 else 129)
        rows.append(dict(host=a,phone=b,prompt=x["prompt"],label=x["label"],cut=cut))
    files = ("EXPONENTS.md","exponents.c","exponents.py","tables.c","tables.py","ribbon.py","read.c",
             "../../../build/cog-to-cogs/natural/device.py")
    return dict(source={k:r.sha(HERE/k) for k in files},parent=LOCK,rows=rows,header=sha256(header()).hexdigest())


def prepare(root):
    lab = root/"exponential"
    lab.mkdir(mode=0o700)
    (lab/"host").symlink_to(root/"host")
    (lab/"android/bin").mkdir(parents=True)
    for k,v in r.load(t.OUT/"freeze.json")["build"].items():
        if k in t.BUILDS:
            continue
        assert r.sha(root/k)==v
        if not k.startswith("host/"):
            os.link(root/k,lab/k)
    r.write(lab/"rotations.h",header())
    r.write(lab/"rotation.bin",(t.OUT/"phone-0.raw").read_bytes()[:t.TABLE])


def build(lab):
    d = {k:v for k,v in r.load(t.OUT/"freeze.json")["build"].items() if k not in t.BUILDS}
    assert len(d)==12 and all(r.sha(lab/k)==v for k,v in d.items())
    assert (lab/"rotations.h").read_bytes()==header()
    assert (lab/"rotation.bin").read_bytes()==(t.OUT/"phone-0.raw").read_bytes()[:t.TABLE]
    return {**d,**{k:r.sha(lab/k) for k in (*t.BUILDS,"rotations.h","rotation.bin")}}


def parse(buf,rows,part):
    result = []
    offset = 0
    for j in part:
        x = rows[j]
        h = struct.unpack_from("<12i",buf,offset)
        offset += 48
        i,n,count,miss,layers,compared,wrong,changed,nexp,absent,modified,rounded = h
        p = len(x["prompt"])
        cut = min(n-1,x["cut"])
        assert i==j and 0<n<=3073-p and count==(p+n-1)*9216 and not miss
        assert layers==6*(cut+1) and compared==(p+cut)*6144
        assert 0<=wrong<=compared and 0<=changed<=compared
        assert 0<=rounded<=modified<=nexp and 0<=absent<=nexp
        ids = list(struct.unpack_from(f"<{n}i",buf,offset))
        offset += n*4
        assert ids[-1]==7 and all(0<=k<65536 and k not in (2,7) for k in ids[:-1])
        z = buf[offset:offset+t.Z]
        offset += t.Z
        vals = memoryview(z).cast("f")
        assert len(vals)==65536 and all(map(math.isfinite,vals))
        if cut==x["cut"]:
            assert max(range(len(vals)),key=vals.__getitem__)==ids[cut]
        events = buf[offset:offset+nexp*8]
        offset += nexp*8
        assert len(events)==nexp*8
        result.append((h,ids,z,events))
    assert offset==len(buf)
    return result


def lookup(records):
    vals = {}
    for h,ids,z,raw in records:
        assert not any(h[j] for j in (6,7,9,10,11)),h
        for k,v in struct.iter_unpack("<4s4s",raw):
            assert vals.setdefault(k,v)==v
    return b"".join(k+v for k,v in sorted(vals.items()))


def host(lab,rows,tag,target=None):
    for suffix in ("","-san"):
        args = [lab/("tables"+suffix),lab/r.GEN,lab/"rotation.bin"]
        if target:
            args.append(target)
        with (OUT/(tag+suffix+".raw")).open("xb") as f,(lab/(tag+suffix+".log")).open("xb") as log:
            sp.run(args,input=t.payload(rows,range(2)).encode(),stdout=f,stderr=log,check=True)
    raw = (OUT/(tag+".raw")).read_bytes()
    assert raw==(OUT/(tag+"-san.raw")).read_bytes()
    rec = parse(raw,rows,range(2))
    print(tag,"sanitizer matched",[o[0] for o in rec],flush=True)
    return rec


def phone(rows,tag):
    result = []
    for j in range(2):
        result.extend(parse((OUT/f"{tag}-{j}.raw").read_bytes(),rows,[j]))
    return result


def collect(lab,meta,serial):
    rows = meta["rows"]
    original = host(lab,rows,"host")
    assert [x[1] for x in original]==[x["host"] for x in rows]
    r.write(lab/"host.bin",lookup(original))
    # Retain the guarded device protocol and the names it checks. Each
    # arm now has one prompt per invocation. The phone rotates natively.
    saved = t.PARTS,t.OUT,t.parse
    try:
        t.PARTS,t.OUT,t.parse = ([0],[1]),OUT,parse
        t.handset(lab,serial,meta)
    finally:
        t.PARTS,t.OUT,t.parse = saved
    r.write(lab/"phone.bin",lookup(phone(rows,"phone")))
    host(lab,rows,"host-cross",lab/"phone.bin")
    assert build(lab)==meta["build"] and inputs()["source"]==meta["source"]
    r.save(OUT/"records.lock",{p.name:r.sha(p) for p in OUT.iterdir()})


def check(meta):
    rows = meta["rows"]
    results = {}
    for suffix in ("","-cross"):
        key = "host"+suffix
        buf = (OUT/(key+".raw")).read_bytes()
        assert buf==(OUT/(key+"-san.raw")).read_bytes()
        results[key] = parse(buf,rows,range(2))
        results["phone"+suffix] = phone(rows,"phone"+suffix)
        for j in range(2):
            f = OUT/f"phone{suffix}-{j}.json"
            log = r.load(f)
            assert log["record"]==r.sha(f.with_suffix(".raw"))
            for q in (log["state"],log["after"]):
                assert q["Thermal Status"]=="0" and q["BatteryLevelLow"]=="false"
    setup,receipt = [r.load(OUT/(k+".json")) for k in ("setup","cleanup")]
    assert setup["freeze"]==r.sha(OUT/"freeze.json") and receipt["absent"]
    assert receipt["before"]["identity"]==["2000","devonn","34"]
    assert receipt["before"]["names"]==r.LISTING and not receipt["before"]["links"]
    assert all(receipt["before"][k]==receipt["after"][k] for k in ("identity","config","names","links"))
    staged = {k:meta["build"]["android/bin/"+k] for k in (*r.PHONE[:-1],"tables")}
    staged.update({r.GEN:meta["build"][r.GEN],"angles.bin":sha256(lookup(results["host"])).hexdigest()})
    assert setup["staged"]==receipt["removed"]==staged
    for own,donor in (t.PHONES,t.PHONES[::-1]):
        data = results[own]
        print(own,len(lookup(data))//8,"distinct scalar arguments")
        for j,x in enumerate(rows):
            base,mixed,other = data[j],results[own+"-cross"][j],results[donor][j]
            assert base[1]==x[own]
            print(x["label"],"observer, crossed",base[0],mixed[0])
            print("same prefix / exponential trace / scores / whole answer",
                  mixed[1][:x["cut"]]==other[1][:x["cut"]],*(a==b for a,b in zip(mixed[1:][::-1],other[1:][::-1])))
    return results


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = inputs()
    if action=="prepare":
        prepare(Path(args[0]).resolve())
        sys.exit()
    if action!="check":
        lab = Path(args[0]).resolve()/"exponential"
        cfg["build"] = build(lab)
    if action=="freeze":
        OUT.mkdir()
        r.save(OUT/"freeze.json",dict(cfg,utc=datetime.now(timezone.utc).isoformat()))
        print(r.sha(OUT/"freeze.json"),flush=True)
    else:
        meta = r.load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action=="run":
            collect(lab,meta,args[1])
        else:
            assert action=="check"
        print(r.sha(OUT/"records.lock"))
        assert r.load(OUT/"records.lock")=={k.name:r.sha(k) for k in OUT.iterdir() if k.name!="records.lock"}
        check(meta)
