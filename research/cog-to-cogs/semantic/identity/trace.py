"""Locate the first rejection on sealed texts without changing one stored field."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
import cases as c
import diagnose
import test_identity

S, r = c.lock.S,c.r


def instrument(folder):
    source = c.lock.sources()
    text = diagnose.instrument("events.c",source["../events.c"],lambda: diagnose.third()+[
        ("if (p==end || end-p>2 || *p=='0') return NULL;",
         """if (p==end || end-p>2 || *p=='0') {
             trace=p==end?"no digits":"invalid digits"; return NULL;
         }"""),
        ("&& p[-1]!='(') return NULL;", """&& p[-1]!='(') {
             trace="number boundary"; return NULL;
         }""")
    ])
    (folder/"baseline.c").write_text(text)
    sp.run(["cc","-Wall","-Wextra","-Werror","-O2","-I",S,folder/"main3.c",
            folder/"store3.c",folder/"baseline.c",folder/"shared.o","-lz","-o",folder/"baseline"],check=True)
    text = text.replace("void extract(document *d)", "void read_mentions(document *d)")
    # Walk through reader 3 as usual. Report its first refusal separately
    # from a rejected join, including when it saw just the narrative prefix.
    line, = [s for s in text.splitlines() if "fprintf(stderr," in s]
    text = text.replace(line,"    if (!d->incomplete) trace=\"complete\";")
    (folder/"trace.c").write_text(text+"\nconst char *reading(void) { return trace; }\n")
    original = (c.HERE/"identity.c").read_text()
    changes = [
        ("static int table(", 'static const char *failure;\nstatic char detail[64];\nstatic int table('),
        ("if (f.state==MADE && (!current || !who[i].last.n)) return 0;",
         """if (f.state==MADE && (!current || !who[i].last.n)) {
            snprintf(detail,sizeof(detail),"%s unavailable at %u",current?"actor":"period",f.number);
            failure=detail; return 0;
        }"""),
        ("if (j>=0) return 0;", 'if (j>=0) { failure="nonunique key"; return 0; }'),
        ("if (j<0 || !attach(&d->facts[j],&f)) return 0;",
         """if (j<0) { failure="no matching key"; return 0; }
                if (!attach(&d->facts[j],&f)) { failure="conflicting payload or extra row"; return 0; }"""),
        ("&& !d->facts[i].length) return 0;",'&& !d->facts[i].length) { failure="missing row"; return 0; }'),
        ("void extract(document *d)", "static void linked(document *d)"),
    ]
    for before,after in changes:
        assert original.count(before)==1
        original = original.replace(before,after)
    (folder/"traced.c").write_text("#include <stdio.h>\n"+original+"""
const char *reading(void);
void extract(document *d) {
    failure="table grammar";
    linked(d);
    const char *reason=reading();
    if (!strcmp(reason,"complete") && d->incomplete) reason=failure;
    fprintf(stderr,"%s\\n",reason);
}
""")
    sp.run(["cc","-Wall","-Wextra","-Werror","-O2","-I",S,folder/"main3.c",
            folder/"store4.c",folder/"trace.c",folder/"traced.c",folder/"shared.o",
            "-lz","-o",folder/"trace"],check=True)


def report(groups):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        test_identity.compile_tools(folder)
        instrument(folder)
        for tool,program,batch in [(tool,prog,b) for tool,prog in
                                   zip(c.lock.READERS,("baseline","trace")) for b in groups]:
            name,step,rows = batch
            if name not in ("old3","rewrites","transfer"):
                continue
            expected = r.load(c.lock.OUT/"host"/f"{tool}-{name}-{step}.json")
            writes,_ = c.requests(*batch)
            inspect = [c.p.t.inspect(w["id"]) for w in writes]
            db = folder/(tool+name+".db")
            obs = sp.run([folder/program,db],input=c.p.t.wire(*writes,*inspect),capture_output=True,check=True)
            docs = [json.loads(line) for line in obs.stdout.splitlines()[1+len(rows):]]
            for doc in docs:
                doc["source"] = r.digest(doc["source"])
            assert docs == expected["loaded"] and r.sha(db)==expected["digest"]
            reasons = obs.stderr.decode().splitlines()
            assert len(reasons)==len(rows)
            for x,d,reason in zip(rows,docs,reasons):
                assert d["incomplete"]==(reason!="complete")
                assert reason!="unclassified"
                if d["incomplete"]:
                    print(tool,name,step,x["key"],reason)
            print(tool,name,step,dict(Counter(reasons)))


if __name__=="__main__":
    assert __debug__
    groups = list(c.phases(Path(sys.argv[1])))
    report(groups)
