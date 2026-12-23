"""Paired early-state transfer on fixed inputs, including on Android."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent/"verification")]
import study as s
import run as r
from pieces import prompt

OUT = s.ROOT/"build/cog-to-cogs/binding-fresh"
MAIN = OUT.parent/"binding/freeze.json"
TRIAL = OUT.parent/"transfer/freeze.json"
LETTERS = ("AB","CD","FH","PQ","VW")
TIMES = (("05:12","09:12"),("22:37","18:37"),("14:29","14:06"),
         ("11:15","11:49"),("07:58","07:02"))
COUNT = len(LETTERS)*len(TIMES)


def plan(vocab):
    assert s.digest(MAIN) == "8165744f2eacab31194e91ab2882ab98cac7d4e39e4d185ffa795a57d4e65b14"
    assert s.digest(TRIAL) == "de4ca1f3537d6ef6c9f6c813f7caf59668c2bd856c095260261f0839678e0d5f"
    reverse = {text:i for i,text in vocab.items()}
    old = r.load(MAIN)["rows"][0]["prompt"]
    for a,names in enumerate(LETTERS):
        for b,times in enumerate(TIMES):
            asked = names[(a+b)%2]
            for first in (0,1):
                for listed in (0,1):
                    docs = [f"Bus {names[first]} goes to Knoll, and bus {names[1-first]} goes to Moss.",
                            f"On today's schedule {names[listed]} leaves at {times[0]} and {names[1-listed]} at {times[1]}."]
                    q = f"What time does bus {asked} leave?"
                    target = times[names[listed]!=asked]
                    pieces = old.copy()
                    for pos,name in zip((53,61,71,79,95),(names[first],names[1-first],names[listed],names[1-listed],asked)):
                        pieces[pos] = reverse[(" "+name).encode()]
                    for pos,t in zip((75,82),times):
                        pieces[pos],pieces[pos+2] = [reverse[v.encode()] for v in t.split(":")]
                    x = dict(docs=docs,question=q,bus=asked,route=int(names[first]!=asked),time=int(names[listed]!=asked),
                             target=target,times=times,prompt=pieces)
                    assert b"".join(vocab[i] for i in pieces[1:]) == prompt(x,dict(passage_ids=[0,1],history_ids=[]))
                    yield x


def sources():
    return {**s.sources(), **{k:s.digest(HERE/k) for k in ("fresh.c","fresh.py","FRESH.md")},
            **{f"../verification/{k}":s.digest(HERE.parent/"verification"/k) for k in ("run.py","pieces.py","audit.py")},
            **{f"../../memory/{k}":s.digest(HERE.parents[1]/"memory"/k) for k in ("facts.c","facts.h","movement.h","relations.h")}}


def build(lab):
    assert r.sha(r.HELPER)==r.HELPER_SHA
    result = {**s.build(lab),**{k:r.sha(lab/k) for k in (
        "pieces","fresh","fresh-san","android/bin/fresh",*("android/bin/"+v for v in r.LIBS))}}
    trial = r.load(TRIAL)
    assert all(result["android/bin/"+v]==trial["build"]["android/bin/"+v] for v in r.LIBS)
    return result


def freeze(lab):
    files = build(lab)
    table = sp.run([lab/"pieces",lab/s.GEN],input=" ".join(map(str,range(65536))).encode(),capture_output=True,check=True)
    vocab = {int(i):bytes.fromhex(x) for i,e,x in (line.split(" ") for line in table.stdout.decode().splitlines())}
    examples = list(plan(vocab))
    ids = {i for x in examples for i in x["prompt"]}
    assert len(examples)==100 and len({tuple(x["prompt"]) for x in examples})==100
    OUT.mkdir()
    s.save(OUT/"freeze.json",dict(utc=r.now(),examples=examples,source=sources(),build=files,
                                 helper=r.HELPER_SHA,pieces={i:vocab[i].hex() for i in ids}))
    print(s.digest(OUT/"freeze.json"))


def inputs(n,examples):
    return "".join("\n".join([x["question"],*x["docs"]," ".join(map(str,x["prompt"]))])+"\n"
                   for x in examples[n*4:n*4+4])


def host(lab,examples):
    for exe,platform,n in (("fresh-san","san",1),("fresh","host",COUNT)):
        for j in range(n):
            p = OUT/f"{platform}-{j}.jsonl"
            if p.exists():
                continue
            with p.open("xb") as f, (lab/(p.stem+".log")).open("xb") as log:
                sp.run([lab/exe,lab/s.GEN],input=inputs(j,examples).encode(),stdout=f,stderr=log,check=True)


def handset(lab,examples,serial):
    sys.path.insert(0,str(r.HELPER.parent))
    import device
    folder = OUT/("visit-"+str(len(list(OUT.glob("visit-*")))))
    device.OUT = folder
    d = device.Device(lab)
    assert d.serial==serial and not d.owner.exists()
    before = d.snapshot()
    assert before["names"]=="4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
    assert not before["links"]
    files = {k:lab/"android/bin"/k for k in ("fresh",*r.LIBS)}
    files[s.GEN] = lab/s.GEN
    staged = {k:r.sha(p) for k,p in files.items()}
    folder.mkdir()
    s.save(folder/"setup.json",dict(utc=r.now(),freeze=r.sha(OUT/"freeze.json"),state=d.health_check(),staged=staged))
    secret = secrets.token_hex(24)
    dest = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before,dir=dest,secret=secret,staged=staged,serial=serial)
    s.save(d.owner,d.cfg)
    try:
        for name,path in files.items():
            d.call("push",str(path),dest+"/"+name)
        d.remote("chmod 700 fresh")
        assert d.inventory()==staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1]==b"6-7"
        for j in range(COUNT):
            path = OUT/f"phone-{j}.jsonl"
            if path.exists():
                continue
            text = inputs(j,examples)
            assert "\nEOF" not in text
            state = d.health_check()
            reply = d.remote(f"taskset c0 ./fresh {s.GEN} 2>/dev/null <<'EOF'\n{text}EOF\n")
            with path.open("xb") as f:
                f.write(reply)
            s.save(folder/f"{j}.json",dict(state=state,record=r.sha(path)))
    finally:
        assert not d.remote('''for pid in $(pidof fresh); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
        d.cleanup()


def grade(x,text):
    for clock in x["times"]:
        if text in (f"{prefix}{x['bus']} {verb} at {clock}." for prefix in ("Bus ","") for verb in ("leaves","departs")):
            return "correct" if clock==x["target"] else "wrong"
    return "other"


def read(examples,platform):
    data = {}
    source = []
    for j in range(COUNT):
        it = iter(map(json.loads,(OUT/f"{platform}-{j}.jsonl").read_bytes().splitlines()))
        def take(i,m):
            x = 4*j+2*pair+i
            side,mask,ids,answer = next(it)
            assert (side,mask)==(i,m) and ids[-1]==7 and 7 not in ids[:-1]
            data[x,m] = (ids,bytes.fromhex(answer).decode())
        for pair in (0,1):
            for i in (0,1):
                x = examples[4*j+2*pair+i]
                case = next(it)
                assert case[0]=="reader" and case[4]==x["prompt"]
                source.append(case[1:4]==["supported",2,f"Bus {x['bus']} leaves at {x['target']}."])
                take(i,-1)
            for i in (0,1):
                for m in (0,1,3,31):
                    take(i,m)
        assert not list(it)
    assert all(data[i,-1]==data[i,0]==data[i^1,31] for i in range(100))
    grades = [grade(x,data[i,-1][1]) for i,x in enumerate(examples)]
    print(platform,"reader",sum(source),sum(a and b for a,b in zip(source[::2],source[1::2])))
    print("natural",Counter(grades),"pairs",sum(a==b=="correct" for a,b in zip(grades[::2],grades[1::2])))
    print("route ordinal / clock ordinal",Counter((x["route"],x["time"],g) for x,g in zip(examples,grades)))
    print("other",[(i,data[i,-1][1]) for i,g in enumerate(grades) if g=="other"])
    for m in (1,3,31):
        transfer = [data[i,m]==data[i^1,-1] for i in range(100)]
        print(m,sum(transfer),"directions",Counter(
            ("same" if data[i,-1]==data[i^1,-1] else "changed",transfer[i] and transfer[i+1])
            for i in range(0,100,2)))
        print("target after exchange",Counter(grade(examples[i^1],data[i,m][1]) for i in range(100)))
    return data


def check(examples):
    assert (OUT/"host-0.jsonl").read_bytes()==(OUT/"san-0.jsonl").read_bytes()
    seen = set()
    f = r.load(OUT/"freeze.json")
    for visit in OUT.glob("visit-*"):
        setup,c = (r.load(visit/k) for k in ("setup.json","cleanup.json"))
        assert setup["freeze"]==r.sha(OUT/"freeze.json") and c["absent"] and c["removed"]==setup["staged"]
        assert c["removed"]=={k:f["build"][k if k==s.GEN else "android/bin/"+k] for k in (s.GEN,"fresh",*r.LIBS)}
        assert c["before"]["identity"]==["2000","devonn","34"]
        assert all(c["before"][k]==c["after"][k] for k in ("identity","config","names","links"))
        for path in visit.glob("[0-9]*.json"):
            i = int(path.stem)
            item = r.load(path)
            assert i not in seen and item["record"]==r.sha(OUT/f"phone-{i}.jsonl")
            assert item["state"]["Thermal Status"]=="0" and item["state"]["BatteryLevelLow"]=="false"
            seen.add(i)
    assert seen == set(range(COUNT))
    a,b = (read(examples,k) for k in ("host","phone"))
    print("device differences",[(i,m) for i,m in a if a[i,m]!=b[i,m]])


if __name__ == "__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    if action=="freeze":
        freeze(Path(args[0]).resolve())
    else:
        meta = r.load(OUT/"freeze.json")
        vocab = {int(i):bytes.fromhex(v) for i,v in meta["pieces"].items()}
        examples = meta["examples"]
        assert examples==json.loads(json.dumps(list(plan(vocab)))) and meta["source"]==sources()
        if action in ("host","phone"):
            lab = Path(args[0]).resolve()
            assert build(lab)==meta["build"]
            (host if action=="host" else handset)(lab,examples,*args[1:])
        else:
            assert action in ("seal","check")
            lock = OUT/"records.lock"
            hashes = {str(p.relative_to(OUT)):r.sha(p) for p in OUT.rglob("*") if p.is_file() and p!=lock}
            if action=="seal":
                s.save(lock,hashes)
            assert hashes==r.load(lock)
            check(examples)
