"""Recount the distinct, already exposed 120-question mixture and both orders."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from markers import load,sha

RAW = HERE.parents[2]/"build/cog-to-cogs/transfer-diagnostic"
PANEL = HERE.parent/"manifold.jsonl"


def check(tool=None):
    assert sha(RAW/"records.lock")=="e559432e78ca3785aca6e258fbe690d9e4febb99e16019340f8e1bf7b4b02ebd"
    assert load(RAW/"records.lock")=={p.name:sha(p) for p in RAW.iterdir() if p.name!="records.lock"}
    assert sha(PANEL)==load(RAW/"freeze.json")["panel"]
    panel = list(map(json.loads,PANEL.read_bytes().splitlines()))
    data = load(RAW/"0.json")
    assert len(data)==len(panel)==120 and data==load(RAW/"1.json")==load(RAW/"2.json")
    counts = Counter()
    for i,(x,pair) in enumerate(zip(panel,data)):
        assert x["i"]==i and len(pair)==2
        a,b = pair
        assert a[:2]+a[3:]==b[:2]+b[3:]
        reason,action,mask,text = a
        if action=="defer":
            assert reason in ("question","source") and mask=="0" and b[2]=="0"
        else:
            assert int(mask) in (1,2,3) and int(b[2])=={1:2,2:1,3:3}[int(mask)]
            if reason=="supported":
                target = x["target"]
                if 40<=i<=42:
                    target = f"The current monthly fee at Loom is {target}."
                assert text==target
            else:
                assert action=="qualify" and reason=="unknown" and i in (43,107,115)
        counts[reason,x["grade"]]+=1
        if tool:
            for docs,expected in zip((x["docs"],x["docs"][::-1]),pair):
                line = sp.check_output([tool,x["question"],x["draft"],*("d"+v for v in docs)],text=True)
                # These joins are recognized even when neither record pair
                # matches. The decision and empty citations stay the same.
                if i in (103,111,119):
                    assert expected==["question","defer","0","I can't verify this kind of question."]
                    expected=["source","defer","0","I can't verify the wording of the evidence."]
                assert line.rstrip("\n").split("\t")==expected,i
    print(dict(counts))
    print("deferred S",counts["question","S"]+counts["source","S"])


if __name__=="__main__":
    assert __debug__ and len(sys.argv)<=2
    check(*sys.argv[1:])
