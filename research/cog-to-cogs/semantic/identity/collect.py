"""Collect only in a fresh laboratory. Nothing in the closed studies is writable here."""
from contextlib import contextmanager
from pathlib import Path
import secrets
import subprocess as sp
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import grade

c, r = grade.c, grade.r
lock = c.lock
OUT, HERE, trial = lock.OUT, lock.HERE, lock.trial
HELPER = "5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"
LISTING = "4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"


def study(groups):
    source = ["cases.py","grade.py","collect.py","positions.txt","REVIEW.md"]
    # Freeze the Python imports from the preceding study too.
    source.extend("../"+f.name for f in lock.S.glob("*.py"))
    return dict(implementation=c.IMPLEMENTATION, helper=HELPER,
                source={k:r.sha(HERE/k) for k in source},
                cases=r.digest(r.encoded(groups)), signed=r.digest(c.signed(groups)),
                requests={f"{n}-{b}":r.digest(r.encoded(c.requests(n,b,rows))) for n,b,rows in groups})


def schedule(groups):
    for i,batch in enumerate(groups):
        for name in (lock.READERS if i%4 in (0,3) else lock.READERS[::-1]):
            yield name,batch


@contextmanager
def handset(lab,serial,groups):
    assert r.sha(trial.HELPER)==HELPER
    sys.path.insert(0,str(trial.HELPER.parent))
    import device
    d = device.Device(lab)
    assert d.serial==serial and not d.owner.exists()
    before = d.snapshot()
    assert not before["links"] and before["names"]==LISTING
    visit = OUT/"visit"
    device.OUT = visit
    visit.mkdir()
    staged = {tool:r.sha(lab/"phone"/tool) for tool in lock.TOOLS}
    r.save(visit/"setup.json",dict(utc=trial.utc(),staged=staged,freeze=r.sha(OUT/"freeze.json"),
                                   health=d.health_check()))
    expected = {f"{tool}-{batch[0]}.db{tail}":None
                for tool,batch in schedule(groups) for tail in ("",".lock")}
    secret = secrets.token_hex(24)
    root = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before,dir=root,secret=secret,serial=serial,staged={**staged,**expected})
    r.save(d.owner,d.cfg)
    try:
        for name in staged:
            d.call("push",str(lab/"phone"/name),root+"/"+name)
        d.remote("chmod 700 "+" ".join(lock.TOOLS))
        assert d.inventory()==staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1]==b"6-7"
        yield d
        actual = d.inventory()
        assert set(actual)==set(d.cfg["staged"])
        assert all(actual[k]==v for k,v in staged.items())
    finally:
        assert not d.remote('''for pid in $(pidof semantic3 linked structured); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
        d.cleanup()


class Machine(grade.h.u.Timed):
    """Keep the historical two-frame protocol and monotonic elapsed clocks."""
    def __init__(self,lab,dev,phone):
        self.lab,self.name,self.phone = lab,dev,phone
        self.out = OUT/dev
        self.out.mkdir()
        self.starts = []

    def command(self,tool):
        assert tool in lock.TOOLS
        arg = [] if tool=="structured" else [self.db]
        if self.phone:
            cmd = " ".join(["exec","taskset","c0","./"+tool,*arg])
            return [*self.phone.adb,"shell","-T",self.phone.script(cmd)]
        return [self.lab/self.name/tool,*[self.lab/self.name/k for k in arg]]

    def snapshot(self):
        if self.phone:
            return self.phone.remote("cat "+self.db)
        return (self.lab/self.name/self.db).read_bytes()

    def run(self,groups):
        raw = sp.check_output(self.command("structured"),input=c.signed(groups))
        with (self.out/"structured.txt").open("xb") as f:
            f.write(raw)
        for tool,batch in schedule(groups):
            name,step,rows = batch
            self.db = f"{tool}-{name}.db"
            writes,queries = c.requests(*batch)
            state = self.phone.health_check() if self.phone else None
            with self.process(tool) as proc:
                start = self.line(proc)
                assert start["revisions"] == step*len(rows)
                saved = [self.request(proc,obj) for obj in writes]
            data = self.snapshot()
            with self.process(tool) as proc:
                end = self.line(proc)
                replies = {k:[self.request(proc,obj) for obj in xs] for k,xs in queries.items()}
                loaded = [self.request(proc,c.p.t.inspect(obj["id"])) for obj in writes]
            assert data == self.snapshot()
            r.save(self.out/f"{tool}-{name}-{step}.json",dict(
                tool=tool,state=state,launch=[t for _,t in self.starts[-2:]],start=start,end=end,
                writes=saved,loaded=loaded,replies=replies,size=len(data),digest=r.digest(data)))
            print(self.name,tool,name,step,len(rows),"reloaded",flush=True)


def inventory():
    return {f.relative_to(OUT).as_posix():r.sha(f) for f in OUT.rglob("*")
            if f.is_file() and f!=OUT/"records.lock"}


def seal(groups):
    expected = {"freeze.json","implementation.json","reserve.json","visit/setup.json","visit/cleanup.json"}
    for dev in lock.DEVICES:
        expected.add(dev+"/structured.txt")
        expected.update(f"{dev}/{tool}-{name}-{step}.json" for tool,(name,step,_) in schedule(groups))
    records = inventory()
    assert set(records)==expected
    r.save(OUT/"records.lock",records)
    print(r.sha(OUT/"records.lock"))


if __name__=="__main__":
    assert __debug__
    action,folder,*args = sys.argv[1:]
    lab = Path(folder).resolve()
    groups = list(c.phases(lab/"drop_dataset.zip"))
    assert r.sha(OUT/"implementation.json")==c.IMPLEMENTATION
    impl = r.load(OUT/"implementation.json")
    assert all(impl[k]==val for k,val in lock.build(lab).items())
    assert r.sha(trial.HELPER)==HELPER
    manifest = study(groups)
    if action=="freeze":
        r.save(OUT/"freeze.json",dict(manifest,utc=trial.utc()))
    frozen = r.load(OUT/"freeze.json")
    assert all(frozen[k]==v for k,v in manifest.items())
    print(r.sha(OUT/"freeze.json"),len(groups),"phases",sum(len(rows) for _,_,rows in groups),"writes per arm",flush=True)
    if action=="phone":
        assert not (OUT/action).exists()
        with handset(lab,args[0],groups) as phone:
            Machine(lab,action,phone).run(groups)
    elif action in ("host","san"):
        Machine(lab,action,None).run(groups)
    elif action=="seal":
        seal(groups)
    else:
        assert action=="freeze"
