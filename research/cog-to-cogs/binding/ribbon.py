"""Compare both CPU graphs up to the first divergent ribbon sample."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import secrets
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT/"build/cog-to-cogs"
OUT = RAW/"binding-ribbon"
BASE = RAW/"transfer-final"
GEN = "LFM2-350M-Q4_0.gguf"
PHONE = ("libc++_shared.so","libggml-base.so","libggml-cpu.so","libggml.so","libllama.so","ribbon")
LISTING = "4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
HELPER = "5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def write(p,data):
    with p.open("xb") as f:
        f.write(data)


def save(p,x):
    write(p,(json.dumps(x,sort_keys=True,separators=(",",":"))+"\n").encode())


def inputs():
    assert sha(BASE/"records.lock")=="b8fef65f9bb93d1f2ed92de03fafced5cae999f113cce1495c7d5f31fe178749"
    assert sha(RAW/"natural/device.py")==HELPER
    files = ("host/90-stream.json","phone/90-stream.json","freeze.json")
    assert all(sha(BASE/k)==load(BASE/"records.lock")[k] for k in files)
    a,b = [load(BASE/k)["trace"] for k in files[:2]]
    assert len(a["prompt"])==112 and a["prompt"]==b["prompt"]
    assert a["ids"][:3]==b["ids"][:3]==[1098,3460,51739]
    assert [a["ids"][3],b["ids"][3]]==[856,7485]
    paths = ("RIBBON.md","ribbon.c","ribbon.py","read.c","../../../build/cog-to-cogs/natural/device.py",
             *("../../../build/cog-to-cogs/transfer-final/"+p for p in (*files,"records.lock")))
    return dict(prompt=a["prompt"],host=a["ids"],phone=b["ids"],source={p:sha(HERE/p) for p in paths})


def build(lab):
    orig = load(BASE/"freeze.json")["build"]
    d = {k:v for k,v in orig.items() if k==GEN or k.endswith((".so",".dylib"))}
    assert len(d)==12 and all(sha(lab/k)==v for k,v in d.items())
    return {**d,**{k:sha(lab/k) for k in ("ribbon","ribbon-san","android/bin/ribbon")}}


def parse(buf):
    n = 0
    observations = []
    for step in range(4):
        trace = []
        cut = 0
        while True:
            code,count = struct.unpack_from("<ii",buf,n)
            n += 8
            assert 0<count<=3*1024*112 and n+count*4<=len(buf)
            value = buf[n:n+count*4]
            n += count*4
            if code>=0:
                assert code==cut
                cut += 1
                assert count==(65536 if code==34 else 1024*(112 if not step and code<31 else 1))
                name = ("embedding" if not code else "logits" if code==34 else "norm" if code==33
                        else f"block {(code-1)//2} "+("operator" if code%2 else "ffn"))
            else:
                assert cut==1 and -5<=code<=-1
                name = ("rms","mul","matmul","conv","concat")[-1-code]
            trace.append((name,value))
            if code==34:
                break
        observations.append(trace)
    records = list(map(json.loads,buf[n:].splitlines()))
    return buf[:n],observations,records


def validate(buf,expected,cross):
    binary,obs,records = parse(buf)
    assert [r[0] for r in records]==list(range(-3,34 if cross else -2))
    assert records[0][1]==expected and records[0][3]==1
    for step,trace in enumerate(obs):
        z = struct.unpack("<65536f",trace[-1][1])
        assert all(map(isfinite,z)) and z.index(max(z))==expected[step]
        if step==3:
            assert records[0][2]==[z[856],z[7485]]
    for mode,ids,pair,exact,local in records:
        assert ids and ids[-1]==7 and not set(ids[:-1]).intersection({2,7}) and all(0<=i<65536 for i in ids)
        assert len(pair)==2 and all(map(isfinite,pair)) and exact in (0,1,2,3)
        if ids[:3]==expected[:3] and ids[3] in (856,7485):
            assert ids[3]==(856 if pair[0]>=pair[1] else 7485)
        if mode==-2:
            assert exact&1 and ids==expected
        if exact&1:
            assert ids[:4]==expected[:4] and pair==records[0][2]
        if mode==-1:
            assert len(local)==4 and all(len(row)==34 for row in local)
            assert all(0<=count<=1024*(112 if not j and k<31 else 1)
                       for j,row in enumerate(local) for k,count in enumerate(row))
        else:
            assert not local
    return binary,obs,records


def host(lab,payload,key,donor=None):
    prog = "ribbon-san" if key=="san" else "ribbon"
    args = [lab/prog,lab/GEN]+([donor] if donor else [])
    with (OUT/(key+".raw")).open("xb") as dst,(lab/("ribbon-"+key+".log")).open("xb") as log:
        sp.run(args,stdout=dst,stderr=log,input=payload,check=True)
    return (OUT/(key+".raw")).read_bytes()


def handset(lab,serial,payload,meta):
    sys.path.insert(0,str(RAW/"natural"))
    import device
    device.OUT = OUT
    d = device.Device(lab)
    assert d.serial==serial and not d.owner.exists()
    before = d.snapshot()
    assert before["names"]==LISTING and not before["links"]
    files = {GEN:lab/GEN,"host.bin":lab/"ribbon-host.bin",**{k:lab/"android/bin"/k for k in PHONE}}
    staged = {k:sha(p) for k,p in files.items()}
    assert all(staged[k]==meta["build"][k if k==GEN else "android/bin/"+k] for k in (*PHONE,GEN))
    save(OUT/"setup.json",dict(freeze=sha(OUT/"freeze.json"),state=d.health_check(),staged=staged))
    secret = secrets.token_hex(24)
    dest = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before,dir=dest,secret=secret,staged=staged,serial=serial)
    save(d.owner,d.cfg)
    try:
        for name,p in files.items():
            d.call("push",str(p),dest+"/"+name)
        d.remote("chmod 700 ribbon")
        assert d.inventory()==staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1]==b"6-7"
        d.health_check()
        data = d.remote(f"taskset c0 ./ribbon {GEN} host.bin 2>/dev/null <<'EOF'\n{payload.decode()}EOF\n")
        write(OUT/"phone.raw",data)
        save(OUT/"finish.json",dict(state=d.health_check(),record=sha(OUT/"phone.raw")))
        return data
    finally:
        assert not d.remote('''for pid in $(pidof ribbon); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
        d.cleanup()


def record(lab,meta,serial):
    payload = (" ".join(map(str,meta["prompt"]))+"\n").encode()
    san = host(lab,payload,"san")
    baseline = host(lab,payload,"host")
    assert san==baseline
    binary,_,_ = validate(baseline,meta["host"],False)
    write(lab/"ribbon-host.bin",binary)
    print("sanitizer and original host answer match",flush=True)
    phone = handset(lab,serial,payload,meta)
    binary,_,_ = validate(phone,meta["phone"],True)
    write(lab/"ribbon-phone.bin",binary)
    host(lab,payload,"cross",lab/"ribbon-phone.bin")


def check(meta):
    base = (OUT/"host.raw").read_bytes()
    assert base==(OUT/"san.raw").read_bytes()
    foreign,host_obs,h = validate((OUT/"cross.raw").read_bytes(),meta["host"],True)
    assert validate(base,meta["host"],False)==(foreign,host_obs,h[:1])
    _,phone_obs,p = validate((OUT/"phone.raw").read_bytes(),meta["phone"],True)
    receipt,setup,finish = [load(OUT/k) for k in ("cleanup.json","setup.json","finish.json")]
    assert receipt["absent"] and receipt["removed"]==setup["staged"]=={
        GEN:meta["build"][GEN],"host.bin":sha256(foreign).hexdigest(),
        **{k:meta["build"]["android/bin/"+k] for k in PHONE}}
    assert setup["freeze"]==sha(OUT/"freeze.json") and finish["record"]==sha(OUT/"phone.raw")
    for obj in (setup,finish):
        assert obj["state"]["Thermal Status"]=="0" and obj["state"]["BatteryLevelLow"]=="false"
    old = receipt["before"]
    assert old["identity"]==["2000","devonn","34"] and not old["links"] and old["names"]==LISTING
    assert all(old[k]==receipt["after"][k] for k in ("identity","links","names","config"))
    for step,(a,b) in enumerate(zip(host_obs,phone_obs)):
        assert len(a)==len(b)
        diff = []
        for (name,x),(other,y) in zip(a,b):
            assert name==other and len(x)==len(y)
            if x!=y:
                mismatch = [j for j,(u,v) in enumerate(zip(memoryview(x).cast("I"),memoryview(y).cast("I"))) if u!=v]
                j = mismatch[0]
                diff.append((name,len(mismatch),j,*(struct.unpack_from("<f",s,j*4)[0] for s in (x,y))))
        print("step",step,"first difference",diff[:1],"last",diff[-1:],"of",len(a))
    for label,local,donor in (("host",h,p),("phone",p,h)):
        print(label,"natural",local[0][2],"is minus measures",local[0][2][0]-local[0][2][1])
        print("isolated unequal coordinates",local[2][4])
        print("cut, winner, is minus measures, all 4 arrays equal (1=self, 2=donor), complete donor")
        for k,ids,(a,b),match,_ in local[1:]:
            if match&2:
                assert ids[:4]==donor[0][1][:4] and [a,b]==donor[0][2]
            print(k,ids[3] if ids[:3]==local[0][1][:3] else "prefix",a-b,match,ids==donor[0][1])


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        cfg["build"] = build(lab)
    if action=="freeze":
        OUT.mkdir()
        save(OUT/"freeze.json",dict(cfg,utc=datetime.now(timezone.utc).isoformat()))
        print(sha(OUT/"freeze.json"))
    else:
        meta = load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action=="run":
            record(lab,meta,args[1])
            assert build(lab)==meta["build"] and inputs()["source"]==meta["source"]
            save(OUT/"records.lock",{f.name:sha(f) for f in OUT.iterdir()})
        else:
            assert action=="check"
        assert load(OUT/"records.lock")=={p.name:sha(p) for p in OUT.iterdir() if p.name!="records.lock"}
        print(sha(OUT/"records.lock"))
        check(meta)
