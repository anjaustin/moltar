"""Replay the old workload and collect the two new winner-change panels."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import locate
import replay

v = locate.v
trial,r,p,OUT = v.s.trial,v.r,v.p,v.OUT
TAGGED = "99dd33fac13761505ff2c72e76b71d84cca457801a140a7464b261ff2feba608"


def cases(path):
    v.verify_prior()
    assert r.sha(r.OUT/"records.lock")==replay.RECORDS
    assert r.sha(OUT/"implementation.json")==locate.LOCK
    assert r.sha(HERE/"replication.txt")==TAGGED
    assert v.h.manifest(path)==r.load(OUT/"reserve.json")
    new = v.h.select(path)
    assert locate.positions(new)==(HERE/"replication.txt").read_bytes()
    refs = v.reviewed(new,True)
    rows = []
    for g in ("train","dev"):
        for key,text,qa in new[g]:
            op = v.direct(qa)
            events = refs[text]
            edit,other = v.replace(text,events,op)
            rows.append((key,qa,op,[(text,events),(edit,other)]))
    return p.panels(path),rows


def prompts(rows):
    return [dict(passage=text,question=qa["question"]) for _,qa,_,variants in rows for text,_ in variants]


def lists(rows):
    return [[n for _,n in events] for _,_,_,variants in rows for _,events in variants]


def explicit(rows):
    return "".join(" ".join(map(str,[len(xs),*xs]))+"\n" for xs in lists(rows)).encode()


def phases(rows):
    for side,name in enumerate(("base","winner")):
        docs = []
        queries = dict(primary=[],extra=[])
        for j,(_,qa,_,versions) in enumerate(rows):
            name_id = "r"+str(j)
            docs.append(p.t.put(versions[side][0],name_id,side,"game"))
            queries["primary"].append(p.t.ask(qa["question"],name_id))
            queries["extra"].extend(p.t.ask(q,name_id) for q in p.QUESTIONS)
        yield name,docs,queries


def config(old,rows):
    source = {name:r.sha(HERE/name) for name in
              ("replicate.py","replay.py","locate.py","second.txt","replication.txt","SECOND.md","results.py")}
    return dict(implementation=locate.LOCK,prior=replay.RECORDS,source=source,
                sessions=[[name,r.digest(r.encoded([docs,questions]))] for name,docs,questions in
                          [*p.sessions(old),*phases(rows)]],
                model=[r.digest(r.encoded(x)) for x in prompts(rows)],structured=r.digest(explicit(rows)))


@contextmanager
def adapter():
    """Reuse the first collector with a different lab, sessions and requests."""
    prev = trial.OUT,trial.p
    trial.OUT = OUT
    trial.p = SimpleNamespace(model=prompts,inputs=lists,signed=explicit,answers=p.answers,
                              sessions=lambda data: p.sessions(data) if isinstance(data,dict) else phases(data))
    try:
        yield
    finally:
        trial.OUT,trial.p = prev


def stage(lab):
    # Same tool names for the unchanged collection protocol. Check every
    # staged path against the implementation freeze before either visit.
    root = lab/"second"
    files = r.load(OUT/"implementation.json")["build"]
    for key in files:
        if key.endswith(("/semantic","/store2.c")) or key.startswith("android-ndk-"):
            continue
        path = root/(key[:-1] if key.endswith("/semantic2") else key)
        path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        if not path.exists():
            path.symlink_to((lab/key).resolve())
        assert r.sha(path)==files[key]
    return root


def collect(root,target,old,rows,dev=None):
    m = trial.Machine(root,target,dev)
    if not (m.out/"structured.txt").exists():
        m.structured(rows)
    if not (m.out/"fee4.json").exists():
        m.memory(old)
        if dev:
            # Keep the legacy ledger until the helper inventories it.
            dev.cfg["staged"]["legacy.db"] = None
            dev.owner.write_bytes(r.encoded(dev.cfg))
            dev.remote("test ! -e legacy.db\nmv memory.db legacy.db")
    if not (m.out/"winner.json").exists():
        m.file = root/(target+"-fresh.db")
        m.memory(rows)
    m.model(rows)


if __name__=="__main__":
    assert __debug__
    action,folder,*args = sys.argv[1:]
    lab = Path(folder).resolve()
    old,rows = cases(lab/"drop_dataset.zip")
    impl = r.load(OUT/"implementation.json")
    assert all(impl[k]==val for k,val in v.implementation(lab).items())
    cfg = config(old,rows)
    if action=="freeze":
        stage(lab)
        r.save(OUT/"freeze.json",dict(cfg,utc=trial.utc()))
    frozen = r.load(OUT/"freeze.json")
    assert all(frozen[k]==val for k,val in cfg.items())
    print(r.sha(OUT/"freeze.json"),flush=True)
    root = lab/"second"
    with adapter():
        if action in ("host","san","phone"):
            for k,digest in impl["build"].items():
                if not k.startswith("android-ndk-") and not k.endswith("/semantic"):
                    assert r.sha(root/(k[:-1] if k.endswith("/semantic2") else k))==digest
            if action=="phone":
                with trial.handset(root,args[0]) as d:
                    collect(root,action,old,rows,d)
            else:
                collect(root,action,old,rows)
        elif action=="seal":
            assert all(len(list((OUT/g).glob("draft-*.json")))==n for g,n in zip(("host","phone","san"),(200,200,8)))
            trial.table(root)
            r.save(OUT/"records.lock",trial.inventory())
            print(r.sha(OUT/"records.lock"))
        else:
            assert action=="freeze"
