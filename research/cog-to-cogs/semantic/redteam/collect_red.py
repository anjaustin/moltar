"""One visit with two bit-identical release builds and a new sanitizer build."""
from contextlib import contextmanager
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import score_red as score

c=score.c
z,w,r,m=c.z,c.w,c.r,c.m
HERE,OUT=z.HERE,z.OUT
PRIOR=m.OUT/"freeze.json"


def sources():
    assert r.sha(PRIOR)==z.BASE
    assert r.load(PRIOR)["source"]==m.sources()
    assert r.sha(OUT/"reservation.json")==c.RESERVATION
    m.baseline()
    return {k:r.sha(HERE/k) for k in ("PLAN.md","reserve_red.py","positions.txt",
                                     "scenes.py","score_red.py","collect_red.py",
                                     "../context/summary.py","../context/REPRODUCE.md")}


def verify(groups,manifest):
    assert manifest["reservation"]==c.RESERVATION and manifest["base"]==z.BASE
    assert manifest["red"]==sources() and manifest["source"]==m.sources()
    assert manifest["helper"]==m.HELPER and manifest["ndk"]==m.NDK and manifest["drop"]==r.ZIP
    assert manifest["phases"]==w.manifest(groups)
    for device in ("phone","host"):
        assert manifest["binaries"][device]==r.load(PRIOR)["binaries"][device]


@contextmanager
def redirected():
    """Use the old collector with all output confined to a different study."""
    old=m.OUT
    assert old!=OUT and OUT.parent==old.parent and not OUT.is_symlink()
    m.OUT=OUT
    try:
        yield
    finally:
        m.OUT=old


def inventory():
    with redirected():
        return m.inventory()


def main():
    action,root,*args=sys.argv[1:]
    lab=Path(root).resolve()
    groups=c.phases(lab/"drop_dataset.zip")
    spec=dict(m.specification(lab,groups),red=sources(),base=z.BASE,reservation=c.RESERVATION)
    verify(groups,spec)
    if action=="freeze":
        assert list(inventory())==["reservation.json"]
        r.save(OUT/"freeze.json",dict(spec,utc=m.trial.utc()))
    frozen=r.load(OUT/"freeze.json")
    assert all(frozen[k]==value for k,value in spec.items())
    print(r.sha(OUT/"freeze.json"),len(groups),"phases",flush=True)
    if action=="seal":
        files=inventory()
        names={"reservation.json","freeze.json","visit/setup.json","visit/cleanup.json"}
        names.update(f"{dev}/{w.label(g)}.json" for dev in m.DEVICES for g in groups)
        assert names==set(files)
        for dev in m.DEVICES:
            assert not (lab/dev/"stderr").read_bytes()
        assert not (lab/"owner.json").exists()
        r.save(OUT/"records.lock",files)
        print(len(names),"files",r.sha(OUT/"records.lock"))
    elif action in m.DEVICES:
        assert not (OUT/action).exists() and not list((lab/action).glob("*.db*"))
        with redirected():
            if action=="phone":
                with m.handset(lab,args[0],groups) as phone:
                    m.run(lab,action,groups,phone)
            else:
                m.run(lab,action,groups)
    else:
        assert action=="freeze"


if __name__=="__main__":
    assert __debug__
    main()
