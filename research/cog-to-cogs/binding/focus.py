"""Fixed natural prompt controls. Reuse the isolated handset collector."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fresh as f

s,r = f.s,f.r
OLD = f.OUT
OUT = OLD.parent/"binding-focus"
PAIRS = ("AC","BF","DV","HP","QW")
TIMES = (("06:37","12:37"),("14:05","07:05"),("09:49","22:49"),
         ("18:02","05:02"),("11:29","15:29"),("05:37","05:22"),
         ("07:12","07:49"),("09:58","09:29"),("12:15","12:02"),("22:05","22:37"))
MODES = ("first","second","after","alone")


def inputs(j,cases):
    part = cases[16*j:16*j+16]
    if j==24:
        part += cases[400:]
    return str(len(part))+"\n"+"".join(
        c["question"]+"\n"+c["docs"][0]+"\n"+(c["docs"][1] if len(c["docs"])>1 else "")+"\n"
        for c in part)


def plan():
    assert r.sha(OLD/"records.lock")=="0fa9f74b229bcc42aa36be58149cfc52d3ed40c9d1b35b20e66a871856913b49"
    for k,h in r.load(OLD/"records.lock").items():
        assert r.sha(OLD/k)==h
    meta = r.load(OLD/"freeze.json")
    a = []
    for j,names in enumerate(PAIRS):
        for k,times in enumerate(TIMES):
            who = (j+k)%2
            q = f"What time does bus {names[who]} leave?"
            for listed in (0,1):
                table = f"On today's schedule {names[listed]} leaves at {times[0]} and {names[1-listed]} at {times[1]}."
                for mode in MODES:
                    i = who if mode=="first" else 1-who
                    places = ("Knoll","Moss")
                    route = f"Bus {names[i]} goes to {places[i]}, and bus {names[1-i]} goes to {places[1-i]}."
                    docs = [table] if mode=="alone" else [table,route] if mode=="after" else [route,table]
                    a.append(dict(bus=names[who],question=q,docs=docs,target=times[who^listed],
                                  times=list(times),slot=who^listed,mode=mode))
    assert len({f.prompt(c,dict(history_ids=[],passage_ids=range(len(c["docs"])))) for c in a})==400
    assert set(PAIRS).isdisjoint(f.LETTERS) and set(TIMES).isdisjoint(f.TIMES)
    src = {k:r.sha(HERE/k) for k in ("focus.py","FOCUS.md","focus.c","fresh.py","read.c",
           "../../memory/facts.c","../../memory/facts.h","../../memory/movement.h","../../memory/relations.h",
           "../../memory/prompt_builder.h",
           "../verification/pieces.py","../verification/run.py","../verification/audit.py")}
    return dict(source=src,examples=a+meta["examples"][:4],pieces=meta["pieces"],
                helper=r.HELPER_SHA,old=r.sha(OLD/"records.lock"))


def build(lab):
    assert r.sha(r.HELPER)==r.HELPER_SHA
    files = {k:r.sha(lab/k) for k in (s.GEN,"fresh","fresh-san","android/bin/fresh",
             *("android/bin/"+v for v in r.LIBS),*(str(p.relative_to(lab)) for p in (lab/"host/bin").glob("*.0.dylib")))}
    assert all(files[k]==h for k,h in r.load(OLD/"freeze.json")["build"].items()
               if k==s.GEN or k.endswith((".so",".dylib")))
    return files


def score(meta):
    old = list(map(json.loads,(OLD/"host-0.jsonl").read_bytes().splitlines()))
    controls = [old[j] for j in (1,3,13,15)]
    cases = meta["examples"]
    pieces = {int(i):bytes.fromhex(b) for i,b in meta["pieces"].items()}
    assert (OUT/"san-0.jsonl").read_bytes()==(OUT/"host-0.jsonl").read_bytes()
    seen = set()
    for visit in OUT.glob("visit-*"):
        setup,receipt = (r.load(visit/k) for k in ("setup.json","cleanup.json"))
        assert setup["freeze"]==r.sha(OUT/"freeze.json") and receipt["absent"]
        assert setup["staged"]==receipt["removed"]=={k:meta["build"][k if k==s.GEN else "android/bin/"+k]
                                                      for k in (s.GEN,"fresh",*r.LIBS)}
        assert receipt["before"]["identity"]==["2000","devonn","34"]
        assert receipt["before"]["names"]=="4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
        assert not receipt["before"]["links"]
        assert all(receipt["before"][k]==receipt["after"][k] for k in ("identity","names","links","config"))
        for path in visit.glob("[0-9]*.json"):
            item = r.load(path)
            j = int(path.stem)
            assert j not in seen and item["record"]==r.sha(OUT/f"phone-{j}.jsonl")
            assert item["state"]["BatteryLevelLow"]=="false" and item["state"]["Thermal Status"]=="0"
            seen.add(j)
    assert seen==set(range(25))
    results = []
    for device in ("host","phone"):
        data = []
        for j in range(25):
            batch = list(map(json.loads,(OUT/f"{device}-{j}.jsonl").read_bytes().splitlines()))
            assert len(batch)==(20 if j==24 else 16)
            data.extend(batch)
        assert len(data)==len(cases)==404
        results.append(data)
        grades = []
        reader = 0
        for i,(c,line) in enumerate(zip(cases,data)):
            reason,mask,answer,prompt,ids,text = line
            assert ids[-1]==7 and 7 not in ids[:-1] and prompt[0]==1
            full = f.prompt(c,dict(history_ids=[],passage_ids=range(len(c["docs"]))))
            assert b"".join(pieces[x] for x in prompt[1:])==full
            assert len(prompt)==(98 if c.get("mode")=="alone" else 113)
            if i>=400:
                assert c["prompt"]==prompt and controls[i-400][2:]==[ids,text]
                continue
            if (i//4)%2:
                other = data[i-4][3]
                assert sum(a!=b for a,b in zip(prompt,other))==2
            expected = f"Bus {c['bus']} leaves at {c['target']}."
            reader += (reason,mask,answer)==("supported",1<<next(j for j,d in enumerate(c["docs"]) if d.startswith("On ")),expected)
            grades.append(f.grade(c,bytes.fromhex(text).decode()))
        print(device,"reader",reader,"controls",len(controls))
        for j,mode in enumerate(MODES):
            g = grades[j::4]
            print(mode,Counter((x,c["slot"]) for x,c in zip(g,cases[j:400:4])),
                  sum(a==b=="correct" for a,b in zip(g[::2],g[1::2])),"pairs")
            print("vs second",Counter(zip(grades[1::4],g)))
            print("other forms",Counter(bytes.fromhex(data[4*i+j][-1]).decode() for i,x in enumerate(g) if x=="other"))
    print("device differences",[i for i,(a,b) in enumerate(zip(*results)) if a!=b])


if __name__=="__main__":
    assert __debug__
    action,*args = sys.argv[1:]
    cfg = plan()
    if action in ("freeze","host","phone"):
        lab = Path(args[0]).resolve()
        cfg["build"] = build(lab)
    if action=="freeze":
        OUT.mkdir()
        s.save(OUT/"freeze.json",dict(cfg,utc=r.now()))
        print(r.sha(OUT/"freeze.json"))
    else:
        meta = r.load(OUT/"freeze.json")
        assert all(v==meta[k] for k,v in cfg.items())
        if action in ("host","phone"):
            # Keep the exact previously audited binary location and staging
            # code, in a separate laboratory with its own owner file.
            f.inputs,f.OUT = inputs,OUT
            assert sys.modules["study"] is s
            del sys.modules["study"]
            (f.host if action=="host" else f.handset)(lab,cfg["examples"],*args[1:])
        else:
            assert action in ("seal","check")
            lock = OUT/"records.lock"
            hashes = {str(p.relative_to(OUT)):r.sha(p) for p in OUT.rglob("*") if p.is_file() and p!=lock}
            if action=="seal":
                s.save(lock,hashes)
            assert hashes==r.load(lock)
            print(r.sha(lock))
            score(meta)
