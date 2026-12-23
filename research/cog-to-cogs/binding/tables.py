"""Exchange the two machines' sin/cos tables on observed divergent prompts."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import secrets
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ribbon as r

OUT = r.RAW/"binding-tables"
REP = r.RAW/"binding-repetition"
TABLE = 3072*32*12
Z = 65536*4
LOCK = "13fc3ce2092b6e8d893cc083738a7a45f04d71c92552a625f8bc0e9e00e05cca"
BUILDS = ("tables","tables-san","android/bin/tables")
PHONES = ("host","phone")
PARTS = (range(9),range(9,10))


def inputs():
    assert r.sha(REP/"records.lock")==LOCK
    assert r.sha(r.RAW/"natural/device.py")==r.HELPER
    files = {k:r.sha(HERE/k) for k in ("tables.py","TABLES.md","tables.c","ribbon.py","read.c")}
    traces = []

    def keep(path):
        files["../../../build/cog-to-cogs/"+str(path.relative_to(r.RAW))] = r.sha(path)
        return path

    def add(label,lhs,rhs):
        (prompt,a),(other,b) = lhs,rhs
        assert prompt==other and a[-1]==b[-1]==7
        cut = next(i for i,(u,v) in enumerate(zip(a,b)) if u!=v)
        traces.append(dict(label=label,prompt=prompt,host=a,phone=b,cut=cut))

    keep(REP/"records.lock")
    keep(r.RAW/"natural/device.py")
    for i in (27,118,135):
        pair = []
        for dev in PHONES:
            p = keep(REP/f"{dev}-{i//18}.jsonl")
            assert r.sha(p)==r.load(REP/"records.lock")[p.name]
            pair.append(json.loads(p.read_bytes().splitlines()[i%18])[3:5])
        add("names "+str(i),*pair)
    pair = []
    for dev,digest in zip(PHONES,("e1d6bb6d442a2995cee65b98bb5de4533196cb76c8c75e2a182b51754c0861de",
                                  "18de2ca7b596904bcd76853db53999f840e118d704caf992d0e5f7d6355a3d2e")):
        path = keep(r.RAW/"challenge"/dev/"132-0.json")
        assert r.sha(path)==digest
        x = r.load(path)[0]
        pair.append((x["prompt"],x["ids"]))
    add("unresolved schedule",*pair)
    for name,i in (("verification",50),("coverage",55),("coverage",69),("coverage",71),("transfer-final",90)):
        folder = r.RAW/name
        lk = keep(folder/("records.lock" if i==90 else "review.lock"))
        assert r.sha(lk)=={
            "verification":"00ea8e0fcfddc1132deebed1741c8ca8ec3dc2918d29d3a600683058a8fb53ce",
            "coverage":"4993799e7d6fe83cc5edb14d68c2bcb3204fb61acb0c89f38cd238f251569beb",
            "transfer-final":"b8fef65f9bb93d1f2ed92de03fafced5cae999f113cce1495c7d5f31fe178749"}[name]
        hashes = r.load(lk)
        pair = []
        for d in PHONES:
            key = f"{d}/{i}-stream.json"
            p = keep(folder/key)
            assert r.sha(p)==hashes.get("hashes",hashes)[key]
            x = r.load(p)["trace"]
            pair.append((x["prompt"],x["ids"]))
        add(name+" "+str(i),*pair)
    pair = []
    for key,h in (("study/long/1/inspect.json","33877c92532c967d605ee4f7db20cb9ac807d199c2dff3e873e70d41114c9b89"),
                  ("moto/12/json.json","43ea77b1ba0fe4cd716a14f51114bd3880a602177483341ecbec429766758c22")):
        p = keep(r.RAW/"natural"/key)
        assert r.sha(p)==h
        x = r.load(p)
        pair.append((x["prompt"],x["ids"]))
    add("photosynthesis",*pair)
    assert [x["cut"] for x in traces]==[0,0,0,0,9,12,37,3,3,54]
    assert r.sha(keep(r.RAW/"binding-rounding/records.lock"))=="6937c7504d8bd684ddb7575356b82b53e411f5da67b12967f7347fefca295138"
    return dict(rows=traces,source=files)


def build(lab):
    d = {k:v for k,v in r.load(r.BASE/"freeze.json")["build"].items() if k==r.GEN or k.endswith((".dylib",".so"))}
    assert len(d)==12 and all(r.sha(lab/k)==h for k,h in d.items())
    return {**d,**{k:r.sha(lab/k) for k in BUILDS}}


def payload(rows,part):
    return str(len(part))+"\n"+"".join(f"{j} {len(rows[j]['prompt'])} {rows[j]['cut']} "+
        " ".join(map(str,rows[j]["prompt"]))+"\n" for j in part)


def parse(buf,rows,indices):
    pos = TABLE
    out = []
    for j in indices:
        i,n,total,wrong,edits,half = struct.unpack_from("<6i",buf,pos)
        pos += 24
        row = rows[j]
        assert j==i and 0<n<=3073-len(row["prompt"])
        assert total==(len(row["prompt"])+n-1)*9216 and 0<=wrong<=total and 0<=half<=edits<=total
        ids = list(struct.unpack_from(f"<{n}i",buf,pos))
        assert ids[-1]==7 and all(0<=k<65536 and k not in (2,7) for k in ids[:-1])
        pos += 4*n
        logits = buf[pos:pos+Z]
        pos += Z
        z = memoryview(logits).cast("f")
        assert len(z)==65536 and all(map(math.isfinite,z))
        if row["cut"]<n:
            assert max(range(65536),key=z.__getitem__)==ids[row["cut"]]
        else:
            assert not any(z)
        out.append((ids,logits,total,wrong,edits,half))
    assert pos==len(buf)
    return out


def host(lab,rows,tag,donor=None):
    args = [lab/"tables",lab/r.GEN]+([donor] if donor else [])
    data = payload(rows,range(len(rows))).encode()
    for name,suffix in ((tag,""),(tag+"-san","-san")):
        args[0] = lab/("tables"+suffix)
        with (OUT/(name+".raw")).open("xb") as f,(lab/("tables-"+name+".log")).open("xb") as log:
            sp.run(args,stdout=f,stderr=log,input=data,check=True)
    base = (OUT/(tag+".raw")).read_bytes()
    assert base==(OUT/(tag+"-san.raw")).read_bytes()
    parsed = parse(base,rows,range(len(rows)))
    print(tag,"sanitizer matches; native mismatches",sum(x[3] for x in parsed),flush=True)
    if not donor:
        assert not any(x[3] for x in parsed)
    return base[:TABLE]


def handset(lab,serial,meta):
    sys.path.insert(0,str(r.RAW/"natural"))
    import device
    device.OUT = OUT
    d = device.Device(lab)
    assert d.serial==serial and not d.owner.exists()
    before = d.snapshot()
    assert before["names"]==r.LISTING and not before["links"]
    files = {r.GEN:lab/r.GEN,"angles.bin":lab/"host.bin",
             **{k:lab/"android/bin"/k for k in (*r.PHONE[:-1],"tables")}}
    staged = {k:r.sha(path) for k,path in files.items()}
    r.save(OUT/"setup.json",dict(freeze=r.sha(OUT/"freeze.json"),state=d.health_check(),staged=staged))
    secret = secrets.token_hex(24)
    dest = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before,dir=dest,secret=secret,staged=staged,serial=serial)
    r.save(d.owner,d.cfg)
    try:
        for name,p in files.items():
            d.call("push",str(p),dest+"/"+name)
        d.remote("chmod 700 tables")
        assert d.inventory()==staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1]==b"6-7"
        for name,suffix in (("phone",""),("phone-cross"," angles.bin")):
            for j,part in enumerate(PARTS):
                state = d.health_check()
                text = payload(meta["rows"],part)
                cmd = f"taskset c0 ./tables {r.GEN}{suffix} 2>/dev/null <<'EOF'\n{text}EOF\n"
                data = d.remote(cmd)
                p = OUT/f"{name}-{j}.raw"
                r.write(p,data)
                r.save(p.with_suffix(".json"),dict(state=state,after=d.health_check(),record=r.sha(p)))
                parse(data,meta["rows"],part)
    finally:
        assert not d.remote('''for pid in $(pidof tables); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
        d.cleanup()


def collect(lab,meta,serial):
    rows = meta["rows"]
    r.write(lab/"host.bin",host(lab,rows,"host"))
    handset(lab,serial,meta)
    r.write(lab/"phone.bin",(OUT/"phone-0.raw").read_bytes()[:TABLE])
    host(lab,rows,"host-cross",lab/"phone.bin")
    assert build(lab)==meta["build"] and inputs()["source"]==meta["source"]
    r.save(OUT/"records.lock",{p.name:r.sha(p) for p in OUT.iterdir()})


def check(meta):
    rows = meta["rows"]
    results,angles = {},{}
    setup,receipt = [r.load(OUT/(k+".json")) for k in ("setup","cleanup")]
    assert setup["freeze"]==r.sha(OUT/"freeze.json") and receipt["absent"]
    assert receipt["before"]["identity"]==["2000","devonn","34"]
    assert receipt["before"]["names"]==r.LISTING and not receipt["before"]["links"]
    assert all(receipt["before"][k]==receipt["after"][k] for k in ("identity","config","names","links"))
    for label in PHONES:
        for cross in (False,True):
            tag = label+("-cross" if cross else "")
            result = results[label,cross] = []
            for j,part in enumerate(PARTS if label=="phone" else (range(10),)):
                path = OUT/(tag+(f"-{j}" if label=="phone" else "")+".raw")
                buf = path.read_bytes()
                if label=="host":
                    assert buf==(OUT/(tag+"-san.raw")).read_bytes()
                else:
                    receipt_part = r.load(path.with_suffix(".json"))
                    assert receipt_part["record"]==r.sha(path)
                    assert all(q["Thermal Status"]=="0" and q["BatteryLevelLow"]=="false"
                               for q in (receipt_part["state"],receipt_part["after"]))
                assert angles.setdefault(label,buf[:TABLE])==buf[:TABLE]
                result.extend(parse(buf,rows,part))
        raw = (r.RAW/f"binding-rounding/{label}.raw").read_bytes()
        assert angles[label][:112*32*12]==raw[:112*32*12]
        assert results[label,False][8][1]==raw[5494016-Z:5494016]
    staged = {k:meta["build"]["android/bin/"+k] for k in (*r.PHONE[:-1],"tables")}
    staged.update({r.GEN:meta["build"][r.GEN],"angles.bin":sha256(angles["host"]).hexdigest()})
    assert setup["staged"]==receipt["removed"]==staged
    a,b = [memoryview(angles[k]).cast("I") for k in PHONES]
    diff = [sum(u!=v for u,v in zip(a[j::3],b[j::3])) for j in range(3)]
    assert not diff[0]
    print("theta, cosine, sine differences",diff)
    for key,opposite in (PHONES,PHONES[::-1]):
        print(key,"label, sample, historical match, native and crossed misses, changed floats/halves, exact scores, complete donor, own and crossed margin")
        for row,nat,mix,target in zip(rows,results[key,False],results[key,True],results[opposite,False]):
            assert nat[4:]==(0,0)
            k = row["cut"]
            def gap(record):
                z = memoryview(record[1]).cast("f")
                return z[row["host"][k]]-z[row["phone"][k]]
            exact = mix[0][:k]==target[0][:k] and mix[1]==target[1]
            print(row["label"],k+1,nat[0]==row[key],nat[3],mix[3],mix[4],mix[5],exact,
                  mix[0]==target[0],gap(nat),gap(mix))
        print("coordinates",sum(q[2] for k in (True,False) for q in results[key,k]))
    return results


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
