"""Complete the scalar exchange through EOG, including split-cache attention."""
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
import exponents as e

t,r = e.t,e.r
OUT = r.RAW/"binding-tail"
LOCK = "77a348606a4f95dca1037ad6cbaaaf4c0f82a041278a4fc5bc29db2565ce38cd"


def headers():
    code = (HERE/"exponents.c").read_bytes()
    tiles = code[code.index(b"static float weight("):code.index(b"static bool attention(")]
    return {"rotations.h":e.header(),"tiles.h":tiles,
            "rotation.bin":(t.OUT/"phone-0.raw").read_bytes()[:t.TABLE]}


def inputs():
    assert r.sha(e.OUT/"records.lock")==LOCK
    assert all(r.sha(e.OUT/k)==v for k,v in r.load(e.OUT/"records.lock").items())
    meta = r.load(e.OUT/"freeze.json")
    assert all(meta[k]==v for k,v in e.inputs().items())
    row = meta["rows"][1]
    previous = e.phone(meta["rows"],"phone-cross")[1][1]
    assert previous[:415]==row["host"][:415] and (previous[415],row["host"][415])==(916,730)
    files = ("TAIL.md","tail.c","tail.py","exponents.c","exponents.py","tables.c","tables.py","ribbon.py",
             "read.c","../../../build/cog-to-cogs/natural/device.py")
    return dict(parent=LOCK,source={k:r.sha(HERE/k) for k in files},rows=[dict(row,cut=415)])


def prepare(root):
    lab = root/"tail"
    lab.mkdir(mode=0o700)
    (lab/"host").symlink_to(root/"host")
    (lab/"android/bin").mkdir(parents=True)
    for k,v in r.load(t.OUT/"freeze.json")["build"].items():
        if k not in t.BUILDS:
            assert r.sha(root/k)==v
            if not k.startswith("host/"):
                os.link(root/k,lab/k)
    for key,data in headers().items():
        r.write(lab/key,data)


def build(lab):
    core = e.build(lab)
    assert all((lab/k).read_bytes()==v for k,v in headers().items())
    return dict(core,**{"tiles.h":r.sha(lab/"tiles.h")})


def parse(buf,rows,part):
    assert list(part)==[0] and len(rows)==1
    h = struct.unpack_from("<14i",buf)
    n,rot,miss,heads,split,alive,ambiguity,altered,used,size,absent,changed,rounded,order = h
    assert 0<n<=3073-81 and rot==(n+80)*9216 and 0<=miss<=rot
    assert heads==(n+80)*96 and 0<=split<=heads and 0<alive<512
    assert ambiguity>=0 and 0<=altered<=heads*64 and used>=size>0
    assert 0<=absent<=used and 0<=rounded<=changed<=used and 0<=order<=size
    ids = list(struct.unpack_from(f"<{n}i",buf,56))
    assert ids[-1]==7 and all(0<=i<65536 and i not in (2,7) for i in ids[:-1])
    pos = 56+n*4
    z = []
    for cut in (54,129,415):
        raw = buf[pos:pos+t.Z]
        pos += t.Z
        v = memoryview(raw).cast("f")
        assert len(v)==65536 and all(map(math.isfinite,v))
        if cut<n:
            assert max(range(len(v)),key=v.__getitem__)==ids[cut]
        else:
            assert not any(v)
        z.append(raw)
    assert len(buf)-pos==size*12
    return h,ids,z,buf[pos:]


def clean(data):
    h,_,_,raw = data
    assert not any(h[i] for i in (2,6,7,10,11,12,13)),h
    buf = bytearray(raw)
    ints = memoryview(buf).cast("I")
    assert min(ints[2::3])>0 and sum(ints[2::3])==h[8]
    ints[2::3] = memoryview(bytes(len(raw)//3)).cast("I")
    return bytes(buf)


def host(lab,rows,tag,donor=None):
    for suffix in ("","-san"):
        args = [lab/("tables"+suffix),lab/r.GEN,lab/"rotation.bin"]
        if donor:
            args.append(donor)
        with (OUT/(tag+suffix+".raw")).open("xb") as dst,(lab/(tag+suffix+".log")).open("xb") as log:
            sp.run(args,input=t.payload(rows,[0]).encode(),stdout=dst,stderr=log,check=True)
    assert r.sha(OUT/(tag+".raw"))==r.sha(OUT/(tag+"-san.raw"))
    x = parse((OUT/(tag+".raw")).read_bytes(),rows,[0])
    print(tag,"sanitizer matched",x[0],flush=True)
    return x


def collect(lab,meta,serial):
    rows = meta["rows"]
    own = host(lab,rows,"host")
    assert own[1]==rows[0]["host"]
    r.write(lab/"host.bin",clean(own))
    saved = t.PARTS,t.OUT,t.parse
    try:
        t.PARTS,t.OUT,t.parse = ([0],),OUT,parse
        t.handset(lab,serial,meta)
    finally:
        t.PARTS,t.OUT,t.parse = saved
    phone = parse((OUT/"phone-0.raw").read_bytes(),rows,[0])
    r.write(lab/"phone.bin",clean(phone))
    host(lab,rows,"host-cross",lab/"phone.bin")
    assert build(lab)==meta["build"] and inputs()["source"]==meta["source"]
    r.save(OUT/"records.lock",{p.name:r.sha(p) for p in OUT.iterdir()})


def check(meta):
    rows = meta["rows"]
    observations = {}
    for suffix in ("","-cross"):
        assert r.sha(OUT/f"host{suffix}.raw")==r.sha(OUT/f"host{suffix}-san.raw")
        f = OUT/f"phone{suffix}-0.raw"
        info = r.load(f.with_suffix(".json"))
        assert info["record"]==r.sha(f)
        for q in (info["state"],info["after"]):
            assert q["Thermal Status"]=="0" and q["BatteryLevelLow"]=="false"
        for key,path in (("host",OUT/f"host{suffix}.raw"),("phone",f)):
            observations[key+suffix] = parse(path.read_bytes(),rows,[0])
    setup,receipt = [r.load(OUT/(k+".json")) for k in ("setup","cleanup")]
    assert setup["freeze"]==r.sha(OUT/"freeze.json") and receipt["absent"]
    assert receipt["before"]["identity"]==["2000","devonn","34"]
    assert receipt["before"]["names"]==r.LISTING and not receipt["before"]["links"]
    assert all(receipt["before"][k]==receipt["after"][k] for k in ("identity","links","config","names"))
    staged = {k:meta["build"]["android/bin/"+k] for k in (*r.PHONE[:-1],"tables")}
    staged.update({r.GEN:meta["build"][r.GEN],"angles.bin":sha256(clean(observations["host"])).hexdigest()})
    assert setup["staged"]==receipt["removed"]==staged
    older = r.load(e.OUT/"freeze.json")["rows"]
    old = e.parse((e.OUT/"host.raw").read_bytes(),older,range(2))[1],e.phone(older,"phone")[1]
    previous = r.load(t.OUT/"freeze.json")["rows"]
    score = t.parse((t.OUT/"phone-1.raw").read_bytes(),previous,[9])[0][1]
    for j,(local,target) in enumerate((t.PHONES,t.PHONES[::-1])):
        a,b,d = (observations[k] for k in (local,local+"-cross",target))
        assert a[1]==rows[0][local] and a[2][:2]==[score,old[j][2]]
        print(local,"control",a[0],"crossed",b[0])
        print("same counts and order / scores 55, 130, 416 / complete answer",
              b[3]==d[3] and not b[0][13],[x==y for x,y in zip(b[2],d[2])],b[1]==d[1])
    return observations


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = inputs()
    if action=="prepare":
        prepare(Path(args[0]).resolve())
        sys.exit()
    if action!="check":
        lab = Path(args[0]).resolve()/"tail"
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
        print(r.sha(OUT/"records.lock"),flush=True)
        assert r.load(OUT/"records.lock")=={k.name:r.sha(k) for k in OUT.iterdir() if k.name!="records.lock"}
        check(meta)
