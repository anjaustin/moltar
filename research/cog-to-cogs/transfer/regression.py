"""Check the current reader without reinterpreting any historical grade.

Use the supplied evidence for the transfer trial, and the actual prompt
for trial 2 (the extra inspected records are tested in live chat). Import
the original independent checks by path so they retain their own corpora.
"""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import diagnostic
import final
import markers


def read(tool,question,docs,users):
    assert len(docs)+len(users)<=16
    line = sp.check_output([tool,question,"",*("d"+d for d in docs),*("u"+q for q,_ in users)],text=True)
    return line.rstrip("\n").split("\t")


def run(tool):
    spec = spec_from_file_location("earlier",HERE.parent/"verification/regression.py")
    earlier = module_from_spec(spec)
    spec.loader.exec_module(earlier)
    earlier.TOOL = tool
    earlier.buses()
    earlier.inventories()
    earlier.tours()
    for name in ("verification","coverage"):
        root = HERE.parent/name
        cases,rows = (final.t.rows(root/(k+".jsonl")) for k in ("cases","answers"))
        assert len(cases)==116
        for i,c in enumerate(cases[:100]):
            result = rows[2*i] if name=="verification" else rows[i]["host"]
            if name=="verification":
                docs = c["docs"]
                users = c["history"]
                expected = result["check"]["reason"],result["delivered"]
            else:
                reply = result["reply"]
                docs = [c["docs"][j] for j in reply["passage_ids"]]
                users = [c["history"][j] for j in reply["history_ids"]]
                expected = reply["verification"]["reason"],reply["response"]
            for order in (docs,docs[::-1]):
                reason,_,_,text = read(tool,c["question"],order,users)
                assert (reason,text)==expected,(name,i,reason,text,expected)
        print(name,100,"positive cases in both orders")
    changes = []
    for c in final.t.panel():
        i,docs = c["i"],c["docs"]
        if len(docs)+len(c["history"])>16:
            assert len(set(docs))==1
            docs = docs[:1]
        reference = final.r.load(final.BASE/f"reader-{i}.json")
        actual = [read(tool,c["question"],order,c["history"]) for order in (docs,docs[::-1])]
        if actual != reference:
            # The archived bulletin doesn't say which road reopened.
            assert reference == [["supported","replace","3","yes"]]*2, i
            assert actual == [["source","defer","0",final.t.SOURCE]]*2, i
            changes.append(i)
    assert changes == [86], changes
    print("244/245 standalone results reproduced in both orders; unnamed road (86) now deferred")
    diagnostic.check(tool)
    answers = (final.t.ROOT/"markers-after/answers.tsv").read_text().splitlines()
    assert len(answers)==1960
    for (_,q,docs,_),expected in zip(markers.cases(),answers):
        assert read(tool,q,docs,[])==expected.split("\t")
    print(len(answers),"placeholder tests reproduced")


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2
    run(Path(sys.argv[1]).resolve())
