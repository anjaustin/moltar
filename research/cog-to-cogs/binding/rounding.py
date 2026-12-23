"""Preserve the first diagnostic and repeat with pre-rotation observations."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import os
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import phase as p

r = p.r
FIRST = p.OUT
p.OUT = OUT = r.RAW/"binding-rounding"
PRIOR = {"freeze.json":"1e78bbe2b9856154e38e8533efe41ab1bdba5a0a43a4fd3fea20f07431e56625",
         "host.raw":"92bbcf1e48c3cc6f87495fe7391bab5dfe061e03602fffa352f5166df82cde56",
         "san.raw":"88ef166bcef54643b28ca2c2dcd88e1d2ca99ca463ac9c0167af6efff072e45b"}


def source():
    text = (HERE/"phase.c").read_text()
    change = {
        "            v[1] = cosf(theta);\n            v[2] = sinf(theta);":"""#ifdef __APPLE__
            __sincosf(theta,v+2,v+1);
#else
            v[1] = cosf(theta);
            v[2] = sinf(theta);
#endif""",
        "        get(t->src[0],q ? (void *)x->q0 : (void *)x->k0,n);\n":"",
        "layer<2 && (t->op==GGML_OP_ROPE":"layer<2 && ((edit<0 && t->op==GGML_OP_MUL && t->ne[0]==D && t->ne[2]==P) || t->op==GGML_OP_ROPE",
        "    if (t->op==GGML_OP_ROPE) {":"""    if (t->op==GGML_OP_MUL) {
        assert(t->type==GGML_TYPE_F32 && (t->ne[1]==H || t->ne[1]==H/2));
        if (t->ne[1]==H) get(t,x->q0,sizeof(x->q0));
        else get(t,x->k0,sizeof(x->k0));
        return true;
    }
    if (t->op==GGML_OP_ROPE) {"""
    }
    for old,new in change.items():
        assert text.count(old)==1
        text = text.replace(old,new)
    return ("#define _DARWIN_C_SOURCE\n"+text).encode()


def inputs():
    assert {k.name:r.sha(k) for k in FIRST.iterdir()}==PRIOR
    cfg = p.inputs()
    old = r.load(FIRST/"freeze.json")
    assert all(old[k]==v for k,v in cfg.items())
    for k in ("rounding.py","ROUNDING.md",*("../../../build/cog-to-cogs/binding-phase/"+n for n in PRIOR)):
        cfg["source"][k] = r.sha(HERE/k)
    return dict(cfg,generated=sha256(source()).hexdigest())


def prepare(root):
    lab = root/"rounding"
    lab.mkdir(mode=0o700)
    for k,v in r.load(FIRST/"freeze.json")["build"].items():
        if k.endswith(("phase","phase-san")):
            continue
        assert r.sha(root/k)==v
        (lab/k).parent.mkdir(parents=True,exist_ok=True)
        os.link(root/k,lab/k)
    r.write(lab/"phase.c",source())


def products(angles,block,key):
    # Float32 inputs have 24 significant bits, so each product fits
    # exactly in a binary64. Test each order against the actual data.
    def single(x):
        return struct.unpack("<f",struct.pack("<f",x))[0]
    trig = memoryview(angles).cast("f")
    x = memoryview(block[key+"0"]).cast("f")
    y = memoryview(block[key]).cast("f")
    width = len(x)//p.P
    errors = [[0]*3 for _ in range(2)]
    for j in range(0,len(x),64):
        for d in range(32):
            a,b = x[j+d],x[j+d+32]
            n = 3*(32*(j//width)+d)
            c,s = trig[n+1:n+3]
            for i,(v,w) in enumerate(((a*c,-b*s),(a*s,b*c))):
                left,right = single(v),single(w)
                for k,value in enumerate((left+right,v+right,left+w)):
                    errors[i][k] += struct.pack("<f",value)!=struct.pack("<f",y[j+d+i*32])
    return errors


def check(meta):
    p.check(meta)
    early = [p.parse((FIRST/(k+".raw")).read_bytes()) for k in ("host","san")]
    host,phone = [p.parse((OUT/(k+".raw")).read_bytes()) for k in ("host","phone")]
    assert early[0][1:]==early[1][1:] and host[0]==early[0][0] and host[2:]==early[0][2:]
    diff = p.compare(early[0][0],early[1][0],4)
    assert [sum(j%3==i for j in diff) for i in range(3)]==[0,16,29]
    for i,(a,b,c) in enumerate(zip(early[0][1],host[1],phone[1])):
        assert all(a[k]==b[k] for k in p.PARTS if k not in ("q0","k0"))
        for k in ("q","k"):
            assert a[k]==a[k+"0"] and b[k]!=b[k+"0"] and c[k]!=c[k+"0"]
            for label,x,t in (("host",b,host[0]),("separate",b,early[1][0]),("phone",c,phone[0])):
                print("rotation differences",label,(2,5)[i],k,products(t,x,k))


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = inputs()
    if action=="prepare":
        prepare(Path(args[0]).resolve())
        sys.exit()
    if action!="check":
        root = Path(args[0]).resolve()
        lab = root/"rounding"
        assert source()==(lab/"phase.c").read_bytes()
        cfg["build"] = p.build(lab)
    if action=="freeze":
        OUT.mkdir()
        r.save(OUT/"freeze.json",dict(cfg,utc=datetime.now(timezone.utc).isoformat()))
        print(r.sha(OUT/"freeze.json"))
    else:
        meta = r.load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action=="run":
            assert not (root/"owner.json").exists()
            p.collect(lab,meta,args[1])
            assert p.build(lab)==meta["build"] and inputs()["source"]==meta["source"]
            r.save(OUT/"records.lock",{k.name:r.sha(k) for k in OUT.iterdir()})
        else:
            assert action=="check"
        print(r.sha(OUT/"records.lock"))
        assert r.load(OUT/"records.lock")=={k.name:r.sha(k) for k in OUT.iterdir() if k.name!="records.lock"}
        check(meta)
