"""Observe the first rejection in each reader; require unchanged inventories."""
from collections import defaultdict
from pathlib import Path
import json
import subprocess as sp
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import check3 as h


def first():
    # Each substitution records a branch the unmodified parser already takes.
    return [
        ('strstr(text, "did not count")) return 0;',
         'strstr(text, "did not count")) { trace="report veto"; return 0; }'),
        ("if (strstr(left, unsafe[i])) return 0;",
         "if (strstr(left, unsafe[i])) { trace=unsafe[i]; return 0; }"),
        ('!ends(left,a,"succeeded on a "))) return 0;',
         '!ends(left,a,"succeeded on a "))) { trace="miss, block or attempt"; return 0; }'),
        ('ends(left,a,"yard and "))) return 0;',
         'ends(left,a,"yard and "))) { trace="list"; return 0; }'),
    ]


def second():
    return [
        ("if (strstr(s,terms[i])) return 1;", "if (strstr(s,terms[i])) { last=terms[i]; return 1; }"),
        ("if (contains(text,veto)) return 0;", "if (contains(text,veto)) { trace=last; return 0; }"),
        ("int bad = contains(begin,unsafe);",
         "int bad = contains(begin,unsafe); if (bad) trace=last;"),
        ("bad |= contains(left,broader) || prev=='?';",
         "if (contains(left,broader) || prev=='?') { if (!bad) trace=last; bad=1; }"),
        ("if ((uncertain || !positive) && !failed) return 0;",
         """if ((uncertain || !positive) && !failed) {
                trace=uncertain?"unresolved attempt":"no positive predicate";
                return 0;
            }"""),
        ("!known_kicker(text,p,p+13)) return 0;",
         '!known_kicker(text,p,p+13)) { trace="unresolved yarder"; return 0; }'),
        ('ends(left,num,"yard and "))) return 0;',
         'ends(left,num,"yard and "))) { trace="list"; return 0; }'),
    ]


def third():
    return [
        ("if (strstr(s,terms[i])) return 1;", "if (strstr(s,terms[i])) { last=terms[i]; return 1; }"),
        ("if (has(text,veto)) return 0;", 'if (has(text,veto)) { trace=last; return 0; }'),
        ("if (kind<0) return 0;", 'if (kind<0) { trace="unresolved yarder"; return 0; }'),
        ('!ends(left,p," yard ")) return 0;',
         '!ends(left,p," yard ")) { trace="unit"; return 0; }'),
        ("    char *new_play=",
         """if (bad) trace = strstr(left,"if ") ? "if substring" :
                strstr(after,"nullif") ? "nullification" : "qualification";
    char *new_play="""),
        ("bad |= has(begin,deny);",
         "if (has(begin,deny)) { if (!bad) trace=last; bad=1; }"),
        ("return (attempt ? success : score) ? MADE : -1;",
         """if (!(attempt ? success : score)) trace=attempt?"attempt":"no positive predicate";
         return (attempt ? success : score) ? MADE : -1;"""),
    ]


def instrument(name, digest, probes):
    src=(HERE/name).read_text()
    assert h.r.digest(src)==digest
    for before,after in probes():
        assert src.count(before)==1
        src=src.replace(before,after)
    lines=src.splitlines()
    (at,)=[i for i,line in enumerate(lines) if line.startswith("    d->incomplete")]
    lines.insert(at,'    trace="unclassified";')
    lines.insert(at+2,'    fprintf(stderr,"%s\\n",d->incomplete ? trace : "complete");')
    prefix='#include <stdio.h>\nstatic const char *trace;\n'
    if probes!=first:
        prefix+='static const char *last;\n'
    return prefix+"\n".join(lines)+"\n"


def compare(root, base, sessions, n):
    by_reason=defaultdict(list)
    for side,(phase,docs,_) in enumerate(sessions):
        wire=h.p.t.wire(*docs,*(h.p.t.inspect(d["id"]) for d in docs))
        out=sp.run([root/"trace",root/base.name],input=wire,capture_output=True,check=True)
        readings=list(map(json.loads,out.stdout.splitlines()))[len(docs)+1:]
        reasons=out.stderr.decode().splitlines()
        assert len(reasons)==len(readings)==len(docs)
        for d in readings:
            d["source"]=h.r.digest(d["source"])
        assert readings==h.r.load(base/"san"/(phase+".json"))["loaded"]
        if side==0:
            original=reasons[:n]
            for j,reason in enumerate(original):
                if reason!="complete":
                    by_reason[reason].append(j)
        else:
            assert reasons==original
    print(base.name,2*n,"primary inventories. First rejection:",dict(by_reason))
    assert "unclassified" not in by_reason


def check(path):
    old,prior,rows=h.u.data(path)
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        src=root/"trace.c"
        sp.run(["make","-s","-C",HERE,"-f","Makefile","-f","revision.mk","-f","checked.mk",
                f"OUT={root}","revision","checked"],check=True)
        versions=[
            (h.r.OUT, "reader.c", first, list(h.p.phases(old))[:2], 86, [HERE/"main.c",HERE/"store.c"]),
            (h.c.OUT, "reader2.c", second, h.c.phases(prior), 100, [HERE/"main.c",root/"store2.c"]),
            (h.OUT, "events.c", third, h.c.phases(rows), 100,
             [root/"main3.c",root/"store3.c",root/"shared.o"]),
        ]
        for base,name,probes,sessions,n,files in versions:
            meta=h.r.load(base/("freeze.json" if probes==first else "implementation.json"))
            src.write_text(instrument(name,meta["source"][name],probes))
            sp.run(["cc","-O2","-Wall","-Wextra","-Werror","-I",HERE,*files,
                    src,"-lz","-o",root/"trace"],check=True)
            compare(root,base,sessions,n)


if __name__=="__main__":
    if not __debug__:
        sys.exit("Verification requires Python assertions")
    check(Path(sys.argv[1]))
