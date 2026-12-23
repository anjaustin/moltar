"""One private device visit. Repeatable local runs write to a separate root."""
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import subprocess as sp
import sys
from time import monotonic_ns as clock

sys.path.insert(0,str(Path(__file__).resolve().parent))
import workload as w
import test_context

HERE, OUT, r = w.HERE,w.OUT,w.r
trial = w.prior.lock.trial
HELPER = "5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"
LISTING = "4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
NDK = "70f1c5165e6d997b18782a49cff71da7a3caacd0c4cd811da24c43359fb83cf6"
DEVICES = ("host","san","phone")


def sources():
    names = ["PLAN.md","Makefile","archive.c","context.h","evidence.c","main.c","reason.c","verify.c",
             "measure.py","test_context.py","workload.py","oracle.py","evaluate.py",
             "../identity/identity.c","../identity/PLAN.md","../identity/positions.txt",
             "../identity/examples.jsonl","../identity/results.json","../ledger.jsonl",
             "../reader.c","../events.c","../semantic.h","../../../toolchain.mk",
             "../../../memory/api_json.h","../../../memory/utf8.h"]
    names.extend("../"+f.name for f in HERE.parent.glob("*.py"))
    names.extend("../identity/"+name+".py" for name in ("cases","lock_build","reservation","schema"))
    return {k:r.sha(HERE/k) for k in names}


def baseline():
    assert r.sha(trial.HELPER)==HELPER
    assert r.sha(HERE/"../identity/results.json")=="e2f398b5eda0804ea3b17397da3fff21603ee64433e8eb1b9750dbfe56cdc315"
    assert r.sha(HERE/"../identity/examples.jsonl")=="2ff85dc953ff1f74d6cce117c421c17cc1fff37136b9697564df0703bc5450af"


def specification(lab,groups):
    baseline()
    assert r.sha(lab/"android-ndk-r27c/source.properties")==NDK
    return dict(source=sources(),helper=HELPER,ndk=NDK,drop=r.ZIP,phases=w.manifest(groups),
                binaries={dev:r.sha(lab/dev/"context") for dev in DEVICES})


def inventory():
    return {p.relative_to(OUT).as_posix():r.sha(p) for p in OUT.rglob("*")
            if p.is_file() and p!=OUT/"records.lock"}


def seal(groups):
    names={"freeze.json","visit/setup.json","visit/cleanup.json"}
    names.update(f"{dev}/{w.label(g)}.json" for dev in DEVICES for g in groups)
    files=inventory()
    assert set(files)==names
    r.save(OUT/"records.lock",files)
    print(len(names),"records",r.sha(OUT/"records.lock"))


@contextmanager
def handset(lab,serial,groups):
    sys.path.insert(0,str(trial.HELPER.parent))
    import device
    d=device.Device(lab)
    assert d.serial==serial and not d.owner.exists()
    before=d.snapshot()
    assert before["names"]==LISTING and not before["links"]
    visit=OUT/"visit"
    visit.mkdir()
    device.OUT=visit
    staged={"context":r.sha(lab/"phone/context")}
    r.save(visit/"setup.json",dict(staged=staged,utc=trial.utc(),freeze=r.sha(OUT/"freeze.json"),
                                   health=d.health_check()))
    files={g["name"]+".db"+suffix:None for g in groups for suffix in ("",".lock")}
    token=secrets.token_hex(24)
    root=d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {token} > "$dir/.owner"
echo "$dir"''')
    d.cfg=dict(before=before,dir=root,secret=token,serial=serial,staged={**staged,**files})
    r.save(d.owner,d.cfg)
    try:
        d.call("push",str(lab/"phone/context"),root+"/context")
        d.remote("chmod 700 context")
        assert d.inventory()==staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1]==b"6-7"
        yield d
        found=d.inventory()
        assert set(found)==set(d.cfg["staged"]) and found["context"]==staged["context"]
    finally:
        assert not d.remote('''for pid in $(pidof context); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
        d.cleanup()


class Run:
    def __init__(self,root,phone=None):
        self.root,self.phone=root,phone

    @contextmanager
    def process(self):
        if self.phone:
            cmd=[*self.phone.adb,"shell","-T",
                 self.phone.script(f"exec taskset c0 ./context {self.db}")]
        else:
            cmd=[self.root/"context",self.root/self.db]
        with (self.root/"stderr").open("ab") as log:
            t=clock()
            with sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE,stderr=log) as p:
                try:
                    initial=json.loads(p.stdout.readline())
                    yield p,dict(initial,launch_ns=clock()-t)
                finally:
                    p.stdin.close()
                    assert not p.stdout.read() and p.wait(timeout=60)==0

    def snapshot(self):
        return self.phone.remote("cat "+self.db) if self.phone else (self.root/self.db).read_bytes()

    @staticmethod
    def send(p,obj):
        wire=r.encoded(obj)
        start=clock()
        p.stdin.write(wire)
        p.stdin.flush()
        row=json.loads(p.stdout.readline())
        first=clock()-start
        if "answer" in row:
            assert set(row)=={"answer"} and row["answer"]
            meta=json.loads(p.stdout.readline())
            row.update(meta,first_ns=first,complete_ns=clock()-start)
        if "source" in row:
            row["source"]=r.digest(row["source"])
        return row

    def phase(self,g):
        self.db=g["name"]+".db"
        assert self.db.replace(".db","").isalnum()
        state=self.phone.health_check() if self.phone else None
        with self.process() as (p,start):
            writes=[self.send(p,x["wire"]) for x in g["writes"]]
        raw=self.snapshot()
        with self.process() as (p,end):
            rejected=[self.send(p,obj) for obj,_ in g["reject"]]
            answers=[self.send(p,x["wire"]) for x in g["queries"]]
            entered=[x["wire"] for x in g["writes"]]
            loaded=[self.send(p,dict(op="inspect",id=x.get("key",x["id"]))) for x in entered]
        assert self.snapshot()==raw
        return dict(start=start,end=end,writes=writes,rejected=rejected,loaded=loaded,
                    answers=answers,digest=r.digest(raw),size=len(raw),state=state)


def run(lab,dev,groups,phone=None):
    folder=OUT/dev
    folder.mkdir()
    machine=Run(lab/dev,phone)
    for g in groups:
        raw=machine.phase(g)
        r.save(folder/(w.label(g)+".json"),raw)
        print(dev,w.label(g),raw["end"]["entries"],"entries,",len(raw["answers"]),"answers",flush=True)
    assert not (lab/dev/"stderr").read_bytes()


if __name__=="__main__":
    assert __debug__
    action,folder,*args=sys.argv[1:]
    lab=Path(folder).resolve()
    groups=w.phases(lab/"drop_dataset.zip")
    spec=specification(lab,groups)
    if action=="freeze":
        OUT.mkdir()
        r.save(OUT/"freeze.json",dict(spec,utc=trial.utc()))
    frozen=r.load(OUT/"freeze.json")
    assert all(frozen[k]==v for k,v in spec.items())
    print(r.sha(OUT/"freeze.json"),len(groups),"phases",flush=True)
    if action=="phone":
        assert not (OUT/action).exists()
        with handset(lab,args[0],groups) as phone:
            run(lab,action,groups,phone)
    elif action in ("host","san"):
        run(lab,action,groups)
    elif action=="seal":
        seal(groups)
    else:
        assert action=="freeze"
