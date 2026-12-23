"""Third measurements. Use the frozen collector for transport and storage."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import third
import test_checked as controls

a = third.a
r,p,c,v,trial,OUT = a.r,a.p,a.c,a.v,a.trial,a.OUT
CASES = "40ee9d2b7c10fb53ba7e7a58ef13e40f248d7fafe41747f8dd3e3630304a62a1"


def batches(old,previous,rows):
    yield "legacy",list(p.sessions(old))
    yield "prior",[("prior-"+k,d,q) for k,d,q in c.phases(previous)]
    fresh=[]
    for k,docs,qs in c.phases(rows):
        qs["sentence"]=[dict(obj,op="explain") for obj in qs["primary"]]
        fresh.append((k,docs,qs))
    yield "fresh",fresh
    texts = [p.t.TEXT+" "+s for s in controls.BLOCK] + [s for s,_ in controls.EVENTS]
    writes = [p.t.put(text,str(i),op="game") for i,text in enumerate(texts)]
    probes = [p.t.ask(q,obj["id"]) for obj in writes for q in p.QUESTIONS]
    name = "eligibility"
    revised = []
    for i,verb in enumerate(("made","missed","planned","made")):
        text = f"Éva {verb} a 56-yard field goal. He made a 44-yard field goal."
        revised.append((name+str(i),[p.t.put(text,name,i,"game")],
                        {"primary":[p.t.ask(p.t.LONG,name)],"sentence":[controls.explain(p.t.LONG,name)]}))
    yield "controls",[("controls",writes,{"checks":probes}),*revised]


def data(path):
    old,previous=c.cases(path)
    rows=third.rows(path)
    assert r.digest(r.encoded(rows))==CASES
    return old,previous,rows


def spec(groups):
    src={k:r.sha(HERE/k) for k in ("third.py","THIRD.md","third.txt","run3.py","check3.py")}
    return dict(source=src, cases=CASES, implementation=third.LOCK, prior=a.SECOND,
                sessions=[[db,k,r.digest(r.encoded([writes,qs]))] for db,ss in batches(*groups)
                          for k,writes,qs in ss],
                model=[r.digest(r.encoded(x)) for x in c.prompts(groups[2])],
                structured=r.digest(c.explicit(groups[2])))


@contextmanager
def adapter():
    prev=trial.OUT,trial.p
    trial.OUT=OUT
    trial.p=SimpleNamespace(model=c.prompts,inputs=c.lists,signed=c.explicit,
                            answers=p.answers,sessions=iter)
    try:
        yield
    finally:
        trial.OUT,trial.p=prev


class Timed(trial.Machine):
    @contextmanager
    def process(self,tool):
        self.launch=trial.clock()
        self.tool=tool
        with super().process(tool) as proc:
            yield proc

    def line(self,proc):
        value=super().line(proc)
        if self.launch:
            self.starts.append([self.tool,trial.clock()-self.launch])
            self.launch=0
        return value

    def request(self,proc,obj):
        if obj["op"]!="explain":
            return super().request(proc,obj)
        wire=r.encoded(obj)
        start=trial.clock()
        proc.stdin.write(wire)
        proc.stdin.flush()
        answer=self.line(proc)
        first=trial.clock()-start
        assert set(answer)=={"answer"} and answer["answer"]
        answer.update(self.line(proc),first_ns=first,complete_ns=trial.clock()-start)
        return answer


def stage(root,lab,impl):
    for key,digest in impl["build"].items():
        if key.startswith("android-ndk-"):
            continue
        target=root/key
        source=lab/(key+"3" if key.endswith("/semantic") else key)
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        if not target.exists():
            target.symlink_to(source.resolve())
        assert target.resolve()==source.resolve() and r.sha(target)==digest


def run(root,target,groups,device=None):
    machine=Timed(root,target,device)
    machine.starts=[]
    if not (machine.out/"structured.txt").exists():
        machine.structured(groups[2])
    for db,sessions in batches(*groups):
        if (machine.out/(sessions[-1][0]+".json")).exists():
            continue
        machine.file=root/f"{target}-{db}.db"
        machine.memory(sessions)
        if device:
            name=db+".db"
            device.cfg["staged"][name]=None
            device.owner.write_bytes(r.encoded(device.cfg))
            device.remote(f"test ! -e {name}\nmv memory.db {name}")
    machine.model(groups[2])
    r.save(machine.out/"starts.json",machine.starts)


if __name__=="__main__":
    assert __debug__
    action,folder,*args=sys.argv[1:]
    lab=Path(folder).resolve()
    groups=data(lab/"drop_dataset.zip")
    impl=r.load(OUT/"implementation.json")
    assert all(impl[k]==val for k,val in a.build(lab).items())
    cfg=spec(groups)
    root=lab/"third"
    stage(root,lab,impl)
    if action=="freeze":
        r.save(OUT/"freeze.json",dict(cfg,utc=trial.utc()))
    meta=r.load(OUT/"freeze.json")
    assert all(meta[k]==val for k,val in cfg.items())
    print(r.sha(OUT/"freeze.json"),flush=True)
    with adapter():
        if action=="phone":
            with trial.handset(root,args[0]) as device:
                run(root,action,groups,device)
        elif action in ("host","san"):
            run(root,action,groups)
        elif action=="seal":
            for dev,n in [("host",200),("phone",200),("san",8)]:
                assert len(list((OUT/dev).glob("draft-*.json")))==n
                assert (OUT/dev/"starts.json").exists()
            trial.table(root)
            r.save(OUT/"records.lock",trial.inventory())
            print(r.sha(OUT/"records.lock"))
        else:
            assert action=="freeze"
