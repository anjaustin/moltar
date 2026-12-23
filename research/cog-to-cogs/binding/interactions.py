"""Fill the seven missing combinations of four groups of block 5 reads."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import receivers as probe

t,s = probe.t,probe.study
BASE = probe.OUT
OUT = t.RAW/"binding-interactions"
LOCK = "1060e80946ffb2b4a9042e58cab44e0040c5723f7096a3d20a2b8f04de29705a"
PARTS = (1,4,32,218)
ALL = [sum(v for j,v in enumerate(PARTS) if k>>j&1) for k in range(16)]
MASKS = [0,255,33,36,37,218,219,222,250]


def inputs():
    assert t.sha(BASE/"records.lock")==LOCK
    assert all(t.sha(BASE/k)==v for k,v in t.load(BASE/"records.lock").items())
    meta = t.load(BASE/"freeze.json")
    assert all(t.sha(HERE/k)==v for k,v in meta["source"].items())
    assert len(set(ALL))==16 and sorted(set(ALL)-set(meta["masks"]))==MASKS[2:]
    source = dict(meta["source"])
    source.update({k:t.sha(HERE/k) for k in ("interactions.py","INTERACTIONS.md")})
    return dict(source=source,rows=meta["rows"],build=meta["build"],masks=MASKS,parent=LOCK)


def effects(z):
    """Subset expansion on the exact binary values of the recorded logits."""
    assert set(z)==set(ALL)
    result = {}
    for m in ALL:
        a,b = z[m]
        result[m] = Fraction(a)-Fraction(b)-sum(v for k,v in result.items() if k&m==k)
    for m in ALL:
        assert sum(v for k,v in result.items() if k&m==k)==Fraction(z[m][0])-Fraction(z[m][1])
    return [sum(result[m] for j,m in enumerate(ALL) if bin(j).count("1")<=n) for n in range(5)]


def collect(lab,cfg):
    probe.OUT,probe.MASKS = OUT,MASKS
    for name,pairs in (("interactions-san",[0,64]),("interactions",range(0,164,2))):
        probe.run(lab,cfg,name,pairs)
    assert probe.build(lab)==cfg["build"] and inputs()==cfg
    s.save(OUT/"records.lock",{k.name:t.sha(k) for k in OUT.iterdir()})


def combine(data):
    earlier = list(map(json.loads,(BASE/"receivers.jsonl").read_bytes().splitlines()))
    obs = {(i,k):v for i,k,*v in earlier if k in ALL or k<0}
    assert len(obs)==164*11
    idx = []
    for i in range(0,164,2):
        idx += [(i,-1),(i+1,-1)]+[(j,k) for j in (i,i+1) for k in [-2,*MASKS]]
    assert [(i,k) for i,k,*_ in data]==idx
    assert list(map(json.loads,(OUT/"interactions-san.jsonl").read_bytes().splitlines()))==data[:22]+data[704:726]
    checks = controls = 0
    for i,k,ids,z,flags,count in data:
        assert ids[-1]==7 and not {2,7}.intersection(ids[:-1])
        assert len(z)==2 and all(map(math.isfinite,z))
        assert count==(2*(len(ids)-1) if 0<k<255 else 0)
        checks += count
        if (i,k) in obs:
            assert [ids,z,flags,count]==obs[i,k]
            controls += 1
        else:
            assert flags in (0,1,2)
            if flags:
                assert [ids,z]==obs[i,0 if flags==1 else 255][:2]
            obs[i,k] = [ids,z,flags,count]
    assert controls==656 and len(obs)==164*18
    print(len(data),"records, 44 sanitizer,",controls,"controls,",checks,"decoder heads")
    return obs


def report(rows,obs):
    table = {**t.vocab("pieces.tsv"),**t.vocab("interventions.tsv")}
    for group in (range(64),range(64,164)):
        stats = {m:Counter() for m in ALL}
        minimal = Counter()
        sizes = Counter()
        prefixes = lost = nonzero = 0
        errors = [0]*5
        for i in group:
            p,old = rows[i]
            target = t.parse(p,table)[:2]
            seq = {m:obs[i,m][0] for m in ALL}
            assert seq[0]==old
            new = seq[255]
            matches = [m for m in ALL if seq[m]==new]
            if old!=new:
                smallest = [m for m in matches if not any(k!=m and k&m==k for k in matches)]
                minimal[tuple(smallest)] += 1
                sizes[min(bin(ALL.index(k)).count("1") for k in smallest)] += 1
                lost += any(k&m==k and k in matches and m not in matches for k in ALL for m in ALL)
            for m in ALL:
                c = stats[m]
                c["transfers"] += old!=new and seq[m]==new
                c["disruptions"] += old==new and seq[m]!=old
                c["own"] += seq[m]==old
                c["full logits"] += bool(obs[i,m][2]&2)
                if set(seq[m])<=table.keys():
                    text = t.decode(seq[m],table)
                    match = re.fullmatch(r"(?:Bus )?([A-Z]) (?:leaves|departs) at (\d\d:\d\d)\.",text)
                    c["correct"] += bool(match and match.groups()==target)
                else:
                    print("unseen pieces",i,m,seq[m])
            cut = len(old)-(5 if p[75]!=p[82] else 3)
            if all(v[:cut]==old[:cut] for v in seq.values()):
                prefixes += 1
                sums = effects({m:obs[i,m][1] for m in ALL})
                assert sums[4]
                nonzero += sums[4]!=sums[3]
                for n,v in enumerate(sums):
                    errors[n] += v*sums[4]<=0
        print(len(group),"directions")
        for k,v in stats.items():
            print(k,dict(v))
        print("minimal",dict(minimal),"fewest",dict(sizes),"nonmonotone",lost)
        print("common prefixes",prefixes,"nonzero fourth effects",nonzero,"sign failures",errors)


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = inputs()
    if action!="check":
        lab = Path(args[0]).resolve()
        assert probe.build(lab)==cfg["build"]
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(cfg,utc=datetime.now(timezone.utc).isoformat()))
        print(t.sha(OUT/"freeze.json"),flush=True)
    else:
        meta = t.load(OUT/"freeze.json")
        assert all(meta[k]==v for k,v in cfg.items())
        if action=="run":
            collect(lab,cfg)
        else:
            assert action=="check"
        print(t.sha(OUT/"records.lock"))
        assert t.load(OUT/"records.lock")=={p.name:t.sha(p) for p in OUT.iterdir() if p.name!="records.lock"}
        report(cfg["rows"],combine(list(map(json.loads,(OUT/"interactions.jsonl").read_bytes().splitlines()))))
