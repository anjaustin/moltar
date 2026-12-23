"""Regression on missing-value markers, separated from the transfer run.

RAW: the release reader accepted Unspecified, UNKNOWN, Nobody, No, It,
nowhere and Undecided as literal values. NODES: vary the semantic slot,
capitalization, length and prefix. REFLECT: reject reserved identifiers
as the only answer and as an extra source beside a real answer. Preserve
valid words containing those strings. SYNTHESIZE: require no direct
approval for any negative and the precise answer on every positive.
These are generation-free, deliberately adversarial grammar checks.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT/"build/cog-to-cogs"
WORDS = ("unknown","none","tbd","missing","unconfirmed","unspecified","nobody","no",
         "it","nowhere","undecided","someone","pending","unavailable","unclear","unsure",
         "unassigned","unidentified","unresolved","uncertain","withheld","undisclosed",
         "blank","null","unlisted","redacted","they","he","she","anyone","somewhere",
         "either","neither","now","there","who","what","where","when","which")
TRIAL = "de4ca1f3537d6ef6c9f6c813f7caf59668c2bd856c095260261f0839678e0d5f"


def cases():
    for token in WORDS:
        for w in dict.fromkeys((token.capitalize(),token.upper(),token[:2].upper()+token[2:])):
            for q,d,answer in (
                ("What is the capital of Zed?","The capital of Zed is {}.","The capital of Zed is {}."),
                ("Who is the medic on the Fox crew?","The medic on the Fox crew is {}.","{}"),
                ("Which cabin is Leo staying in?","Leo is staying in the {} cabin.","Leo is staying in the {} cabin."),
                ("Where does bus Z go?","Bus Z goes to {}.","Bus Z goes to {}."),
            ):
                yield "missing",q,[d.format(w)],None
                yield "second",q,[d.format("Oak"),d.format(w)],None
                yield "first",q,[d.format(w),d.format("Oak")],None
                value = w+"ford"
                yield "name",q,[d.format(value)],answer.format(value)
        yield "place","Where is Eli?",[f"Eli moved to the {token}."],None
        yield "full word","Where is Eli?",[f"Eli moved to the {token}room."],token+"room"
    for who in ("He","She","They","Nobody","Someone","Unidentified","Anyone","It"):
        yield "actor","Where is Eli?",[f"Eli went to the pond. {who} went to the shop."],None


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def save(p,obj):
    with p.open("x") as f:
        print(json.dumps(obj,separators=(",",":"),sort_keys=True),file=f)


def run(out,exe,rows):
    out.mkdir()
    trial = DATA/"transfer/freeze.json"
    assert sha(trial)==TRIAL
    files = {name:sha(ROOT/name) for name in load(trial)["source"] if name.startswith("research/")}
    if out.name=="markers-before":
        assert sha(exe)==load(trial)["build"]["bin/fact-tool"]
        assert all(load(trial)["source"][k]==h for k,h in files.items())
    save(out/"freeze.json",dict(cases=rows,program=sha(Path(__file__)),reader=sha(exe),files=files,
                                utc=datetime.now(timezone.utc).isoformat()))
    with (out/"answers.tsv").open("xb") as f:
        for _,q,docs,_ in rows:
            f.write(sp.check_output([exe,q,"",*("d"+d for d in docs)]))
    save(out/"records.lock",{p.name:sha(p) for p in out.iterdir()})


def check(out,rows):
    f = load(out/"freeze.json")
    assert f["cases"] == json.loads(json.dumps(rows)) and f["program"] == sha(Path(__file__))
    assert load(out/"records.lock")=={p.name:sha(p) for p in out.iterdir() if p.name!="records.lock"}
    result = (out/"answers.tsv").read_text().splitlines()
    assert len(result)==len(rows)
    counts,bad = Counter(),[]
    for i,((kind,q,docs,expected),entry) in enumerate(zip(rows,result)):
        reason,decision,mask,text = entry.split("\t")
        counts[kind,reason]+=1
        if expected:
            if (reason,decision,mask,text)!=("supported","replace","1",expected):
                bad.append(i)
        elif reason!="source" or decision!="defer" or mask!="0":
            bad.append(i)
    print(out.name,len(rows),len(bad),"failures",bad[:10],counts,sha(out/"records.lock"))
    if out.name!="markers-before":
        assert not bad


if __name__ == "__main__":
    assert __debug__
    mode,directory,*args = sys.argv[1:]
    out = Path(directory)
    items = list(cases())
    if mode=="run":
        run(out,Path(args[0]),items)
    else:
        assert mode=="check"
    check(out,items)
