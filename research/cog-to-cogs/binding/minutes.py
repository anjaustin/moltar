"""Recount the first attention at the minutes, then cross the two paths.

Use the old decision records and the later timed prompts as the source
of the natural replies. Reconstruct the assignment from the timetable.
The four possible combinations of a label swap and a fixed set of clock
writes form a separate two-by-two experiment for each pair.
"""
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t
from name_scores import pieces

ROOT = t.RAW/"binding-formation"
ROW = 2*1024*4+2*64*2
ENTRY = 4*1024*4+2*113*512*2
PAIR = 58*ROW+2*ENTRY


def examples():
    previous = t.load(t.RAW/"binding/freeze.json")["rows"]
    original = {tuple(x["prompt"]):x["ids"] for x in previous}
    fresh = list(t.fresh_cases(t.ledger("fresh.jsonl")))
    original.update((tuple(x["prompt"]),x["out"][-1]) for x in fresh)
    assert len(original)==164
    rows = t.load(ROOT/"freeze.json")["rows"]
    old = {tuple(x["prompt"]) for x in previous}
    assert len(rows)==92 and all((tuple(p) in old)==(i<32) for i,(p,ids) in enumerate(rows))
    assert {tuple(p):ids for p,ids in rows}=={p:ids for p,ids in original.items() if p[75]==p[82]}
    for i,(p,ids) in enumerate(rows):
        q = p.copy()
        q[71],q[79] = p[79],p[71]
        assert rows[i^1][0]==q and p[77]!=p[84]
        assert ids[-3] in (p[77],p[84])
    return rows


def vectors(pair):
    assert len(pair)==PAIR
    x = pair[2*ROW:2*ROW+ENTRY]
    y = pair[2*ROW+ENTRY:2*ROW+2*ENTRY]
    assert x[:16384]==y[:16384]
    changes = []
    for k in (0,1):
        first = 16384+k*113*1024
        changes.append(tuple(j for j in range(113)
                             if x[first+j*1024:first+(j+1)*1024]!=y[first+j*1024:first+(j+1)*1024]))
    assert all(set(c)<=set(range(71,76))|set(range(79,84)) for c in changes)
    data = pair[:2*ROW]+pair[2*(ROW+ENTRY):]
    out = {}
    for j in range(58):
        s,m = (j,-1) if j<2 else divmod(j-2,28)
        buf = data[j*ROW:(j+1)*ROW]
        a,b,k = buf[:4096],buf[4096:8192],buf[8192:]
        out[s,m] = a,b,k
        if m==-1:
            continue
        home,donor = out[s,-1],out[s^1,-1]
        if m==0:
            assert all(x!=y for x,y in zip(home,donor))
        if m in (0,12,20):
            assert out[s,m]==home
        if m in (7,10):
            assert a==donor[0]
        if m==7:
            assert b==donor[1]
            for offset in (0,128):
                part = slice(offset,offset+128)
                assert k[part] not in (home[2][part],donor[2][part])
        if m==10:
            assert b not in (home[1],donor[1])
        if m==11:
            assert a==home[0] and b not in (home[1],donor[1])
        if 12<=m<20:
            assert (a,b)==home[:2]
        if m>=12:
            assert k==(donor if m%2 else home)[2]
    return out,tuple(changes)


def observations(rows,records,raw,table):
    assert len(raw)==46*PAIR and len(records)==2668
    assert {k for _,_,ids,_,_ in records for k in ids}==table.keys()
    used = {**t.vocab("echo.tsv"),**t.vocab("pieces.tsv"),**t.vocab("interventions.tsv")}
    assert all(k not in used or used[k]==v for k,v in table.items())
    cases = {}
    changes = Counter()
    origins = (t.RAW/"binding-origin/origin.bin").read_bytes()
    old = t.load(t.RAW/"binding-origin/freeze.json")["rows"]
    orig = list(map(json.loads,(t.RAW/"binding-origin/origin.jsonl").read_bytes().splitlines()))
    old_keys = {tuple(old[i]["prompt"]):origins[j*256:(j+1)*256] for j,(i,m,ids) in enumerate(orig) if m==-1}
    boundary = t.RAW/"binding-boundary"
    prompts = t.load(boundary/"freeze.json")["rows"]
    reference = {tuple(prompts[i][0]):(ids,z) for i,m,ids,z,_ in
                 map(json.loads,(boundary/"boundary.jsonl").read_bytes().splitlines()) if m==-1}
    for pair in range(46):
        outputs,changed = vectors(raw[pair*PAIR:(pair+1)*PAIR])
        changes[changed]+=1
        for j,((side,arm),v) in enumerate(outputs.items()):
            i,m,ids,z,flag = records[pair*58+j]
            assert (i,m)==(2*pair+side,arm)
            p,natural = rows[i]
            if m==-1:
                assert ids==natural and flag==-1
                assert (ids,z)==reference[tuple(p)]
                if i<32:
                    assert v[2]==old_keys[tuple(p)]
            else:
                assert flag in (0,1,2,3)
                if m in (0,12,20):
                    assert flag&1
                for bit in (0,1):
                    if flag&(1<<bit):
                        assert ids==rows[i^bit][1]
                        if len(ids)==len(natural):
                            assert z==cases[i^bit,-1][1]
            assert len(z)==2 and all(map(math.isfinite,z)) and 2 not in ids
            word = len(natural)-3
            if ids[:word]==natural[:word] and ids[word] in (p[77],p[84]):
                assert z[0]!=z[1] and ids[word]==p[77 if z[0]>z[1] else 84]
            text = t.decode(ids,table)
            assert text and "\0" not in text
            who = used[p[95]].strip().decode()
            clock = re.fullmatch(rf"(?:Bus )?{who} (?:leaves|departs) at (\d\d:\d\d)\.",text)
            cases[i,m] = ids,z,clock[1] if clock else None,v,flag
    assert changes=={((71,72,73,74,75,79,80,81,82,83),)*2:46}
    return cases,changes


def classify(own,other,clock,outside):
    """Report separately whether each isolated change switched the time."""
    assert own and other and own!=other
    if {clock,outside}<={own,other}:
        return clock==other,outside==other
    return "other"


def results(rows,cases,group):
    vocab = {**t.vocab("pieces.tsv"),**t.vocab("echo.tsv")}
    expected = {i:t.parse(rows[i][0],vocab)[1] for i in group}
    def correct(m):
        return {i for i in group if cases[i,m][2]==expected[i]}
    base = correct(-1)
    changed = {i for i in group if rows[i][1]!=rows[i^1][1]}
    clocks = {i for i in group if cases[i,-1][2]!=cases[i^1,-1][2]}
    assert clocks<=changed
    print("directions / changed sequences / changed times / correct",len(group),len(changed),len(clocks),len(base))
    stats = {}
    for m in range(28):
        matched = {i for i in changed if cases[i,m][0]==rows[i^1][1]}
        damage = {i for i in group if i not in changed and cases[i,m][0]!=rows[i][1]}
        moved = {i for i in clocks if cases[i,m][2]==cases[i^1,-1][2]}
        altered = {i for i in group if i not in clocks and cases[i,m][2]!=cases[i,-1][2]}
        c = Counter()
        for i in group:
            ids,z,_,v,flag = cases[i,m]
            p,own = rows[i]
            other = cases[i^1,-1]
            if own[:-3]==other[0][:-3]==ids[:len(own)-3]:
                a,b = cases[i,-1][1]
                c["aligned"] += 1
                c["shift"] += (z[0]-z[1]-(a-b))*(1 if p[95]==p[79] else -1)>0
            for label,a,b in zip(("first","second","keys"),v,other[3]):
                c[label] += a==b
            c["exact"] += bool(flag&2)
        stats[m] = (len(matched),sum(i^1 in matched for i in matched)//2,len(damage),
                    len(moved),sum(i^1 in moved for i in moved)//2,len(altered),
                    len(correct(m)-base),len(base-correct(m)),
                    *(c[k] for k in ("aligned","shift","first","second","keys","exact")))
    # Same clock writes as the starting prompt, with the OTHER label
    # assignment everywhere else: the opposite direction of arm 19 or 27.
    crossed = {}
    for arm in (19,27):
        cross = Counter()
        for i in clocks:
            target = cases[i^1,-1][2]
            via_clock = cases[i,arm][2]
            outside = cases[i^1,arm][2]
            original = cases[i,-1][2]
            cross[classify(original,target,via_clock,outside)] += 1
        assert sum(cross.values())==len(clocks)
        crossed[arm] = dict(cross)
    print("sequence/pairs/damage, time/pairs/damage, gains/losses, aligned/shift, both positions, late keys, exact",stats)
    print("clock / other paths reproduce changed time",crossed)
    return stats,crossed


def positions(rows,raw,cases):
    """Post-collection controls: route words vs a question after the clocks."""
    index = {tuple(prompt):i for i,(prompt,_) in enumerate(rows)}
    def source(i):
        start = (i//2)*PAIR+2*ROW+(i%2)*ENTRY
        return raw[start:start+ENTRY]
    counts = Counter()
    for i,(p,_) in enumerate(rows):
        for pos in (53,71,95):
            q = p.copy()
            if pos==95:
                q[pos] = p[71] if p[95]==p[79] else p[79]
            else:
                second = 60 if pos==53 and p[60] in (p[71],p[79]) else pos+8
                q[pos],q[second] = p[second],p[pos]
            other = index.get(tuple(q))
            if other is None or other<i:
                continue
            left,right = source(i),source(other)
            # Two initial convolutions of width three can affect at most
            # the changed position and its four immediate successors.
            assert left[:16384]==right[:16384]
            possible = {j+offset for j in range(113) if p[j]!=q[j] for offset in range(5)}
            for k in (0,1):
                base = 16384+k*113*1024
                changed = {j for j in range(113) if
                           left[base+1024*j:base+1024*(j+1)]!=right[base+1024*j:base+1024*(j+1)]}
                assert changed<=possible
            counts[pos,"pairs"]+=1
            a,b = cases[i,-1][3],cases[other,-1][3]
            for minute in (0,1):
                x,y = a[minute],b[minute]
                counts[pos,"early"]+=x!=y
                counts[pos,"heads"]+=sum(x[k:k+256]!=y[k:k+256] for k in range(0,4096,256))
                part = slice(128*minute,128*(minute+1))
                counts[pos,"late"]+=a[2][part]!=b[2][part]
            counts[pos,"answer"]+=cases[i,-1][2]!=cases[other,-1][2]
            if pos==95:
                assert a==b
    print("natural positional controls",dict(counts))
    return counts


def destinations(rows,cases):
    """Check both directions of all earlier destination exchanges."""
    table = t.vocab("echo.tsv")
    def route(i):
        return b"".join(table[x] for x in rows[i][0][52:66]).decode()
    effects = Counter()
    for i in range(32):
        if i&4:
            continue
        p,q = rows[i][0],rows[i^4][0]
        assert [k for k in range(len(p)) if p[k]!=q[k]]==list(range(56,65))
        assert route(i).replace("Knoll","X").replace("Moss","Knoll").replace("X","Moss")==route(i^4)
        assert cases[i,-1][0]==cases[i^4,-1][0]
        for arm in (7,19,27):
            effects[arm] += cases[i,arm][0]!=cases[i^4,arm][0]
    print("different replies after a destination exchange /16",dict(effects))
    return effects


def run():
    rows = examples()
    def read(s):
        return (ROOT/("formation"+s)).read_bytes()
    raw,lines = read(".bin"),read(".jsonl").splitlines(keepends=True)
    assert read("-san.bin")==raw[:PAIR]+raw[16*PAIR:17*PAIR]
    assert read("-san.jsonl")==b"".join(lines[:58]+lines[16*58:17*58])
    cases,changes = observations(rows,list(map(json.loads,lines)),raw,pieces(ROOT/"pieces.txt"))
    print("minute input differences",dict(changes))
    print("vocabulary scores in three controls",3*sum(len(ids) for _,ids in rows)*65536)
    positions(rows,raw,cases)
    destinations(rows,cases)
    return [results(rows,cases,g) for g in (range(32),range(32,92))]


if __name__=="__main__":
    assert __debug__
    run()
