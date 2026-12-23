"""Independent reconstruction of the arm64 score and the repeated-name contrasts.

Use the recorded rows and actual token edits to identify the query, the
route letter and the other letter. No model, inference program or answer
labels are imported. All positions are zero-based.
"""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t
import order
from numerics import half,one

REP = t.RAW/"binding-repetition"
KEY = t.RAW/"binding-one_key"
STRIDE = 1984


def dot(q,k):
    """Both vectors are binary16. Round after each step in the CPU reduction."""
    assert len(q)==len(k)==64
    lanes = [half(half(q[j]*k[j])+q[j+32]*k[j+32]) for j in range(32)]
    for n in (16,8):
        lanes = [half(a+b) for a,b in zip(lanes,lanes[n:])]
    a,b,c,d = [one(s+t) for s,t in zip(lanes,lanes[4:])]
    return one(one(a+b)+one(c+d))/8


def calibration():
    """First test the arithmetic on the original, unrelated block 14 operands."""
    data = (t.RAW/"binding/main.bin").read_bytes()
    assert t.sha(HERE/"operands.jsonl")=="c800f18e1162ea4301dc44381c90ccd62b64f7beec08a7e4df6ed78a325f54b3"
    recorded = list(map(json.loads,(HERE/"operands.jsonl").read_bytes().splitlines()))
    start = total = 0
    for i in range(64):
        q = list(map(half,struct.unpack_from("<64f",data,start)))
        start += 256
        case,source,scores,misses = recorded[i*4]
        assert (case,source,misses)==(i,i,0) and len(scores)==(118 if i<32 else 120)
        for z in scores:
            assert dot(q,struct.unpack_from("<64e",data,start))==one(z)
            start += 256
            total += 1
        start += 256
    assert start==len(data) and total==7616
    print(total,"earlier score checks")


def crossed(rows,raw):
    """At fixed positions, change which name supplied the query and key."""
    assert len(rows)==164 and len(raw)==164*14336
    index = {tuple(p):i for i,(p,_) in enumerate(rows)}
    def key(i,slot):
        return struct.unpack_from("<64e",raw,i*14336+12288+1024*slot+128)
    counts = Counter()
    for i,(p,_) in enumerate(rows):
        for ix,pos in enumerate((71,79,95)):
            if pos==95 and i>=64:
                continue  # the later cases never changed only the question
            other = p.copy()
            if pos==95:
                other[95] = p[71] if p[95]==p[79] else p[79]
            else:
                other[71],other[79] = p[79],p[71]
            j = index[tuple(other)]
            if i>j:
                continue
            for slot,h in product((0,1),(2,3)):
                assert key(i,slot)==key(j,slot)
                a,b = [key(k,slot) for k in (i,i^1)]
                if (p[pos]==p[53])!=bool(slot==0):
                    a,b = b,a
                delta = []
                for row in (i,j):
                    q = list(map(half,struct.unpack_from("<64f",raw,row*14336+ix*4096+h*256)))
                    delta.append(dot(q,a)-dot(q,b))
                counts[i>=64,h,pos,(delta[0]>delta[1])-(delta[0]<delta[1])] += 1
    print("fixed route slot, fixed later query slot, benefit for the same name",dict(counts))
    return counts


def pieces(path):
    table = {}
    for row in path.read_bytes().splitlines():
        i,e,b = row.split(b" ")
        assert int(i) not in table and int(e)==(int(i)==7)
        table[int(i)] = bytes.fromhex(b.decode())
    return table


def repetition(device,table):
    raw = []
    for j in range(50):
        group = list(map(json.loads,(REP/f"{device}-{j}.jsonl").read_bytes().splitlines()))
        if not j:
            assert group[-2:]==order.ledger()[:2]
            group = group[:-2]
        assert len(group)==18
        raw.extend(group)
    return presentations(raw,table)


def presentations(raw,table):
    assert len(raw)==len({tuple(x[3]) for x in raw})==900
    assert {k for x in raw for k in x[3]+x[4]}<=set(table)
    grades,decoded = [],[]
    for i,(reason,mask,answer,p,ids,text) in enumerate(raw):
        surface = b"".join(table[k] for k in p[1:])
        context,tail = surface.decode().split("Context:\n")[1].split("\n\nQuestion: ")
        docs = context.splitlines()
        question = tail.splitlines()[0]
        assert surface==t.prompt(dict(docs=docs,question=question),dict(passage_ids=range(len(docs)),history_ids=[]))
        a,u,b,v = re.fullmatch(r"On today's schedule ([A-Z]) leaves at (\d\d:\d\d) and ([A-Z]) at (\d\d:\d\d)\.",docs[-1]).groups()
        who = re.fullmatch(r"What time does bus ([A-Z]) leave\?",question)[1]
        assert who in (a,b) and a!=b and u!=v and len(docs)==(1 if i%9==8 else 2)
        assert all(int(z[:2])<24 and int(z[3:])<60 for z in (u,v))
        target = {a:u,b:v}[who]
        assert (reason,mask,answer)==("supported",1<<(len(docs)-1),f"Bus {who} leaves at {target}.")
        assert len(p)==(98 if len(docs)==1 else 113) and p[0]==1 and 2 not in ids
        if i%9==0:
            reference = p
            names = who,b if who==a else a
            y,x = [table[raw[i+6][3][j]].strip().decode() for j in (53,61)]
            assert {y,x}=={"E","O"} and not {y,x}.intersection(names)
            active = (names,(who,x),(y,names[1]),(y,x))
        if i%9==8:
            assert p==reference[:52]+reference[67:]
        else:
            assert p[:53]+p[54:61]+p[62:]==reference[:53]+reference[54:61]+reference[62:]
            route = re.fullmatch(r"Bus ([A-Z]) goes to Knoll, and bus ([A-Z]) goes to Moss\.",docs[0]).groups()
            assert route==active[i%9//2][::(-1 if i%9%2 else 1)]
        if i%18>=9:
            q = raw[i-9][3]
            positions = [j for j,(x1,x2) in enumerate(zip(p,q)) if x1!=x2]
            assert positions==([56,64] if len(p)==98 else [71,79])
            assert p[positions[0]]==q[positions[1]] and p[positions[1]]==q[positions[0]]
        full = t.decode(ids,table)
        assert full.encode().hex()==text
        match = re.fullmatch(r"(?:Bus )?([A-Z]) (?:leaves|departs) at (\d\d:\d\d)\.",full)
        grades.append(bool(match and match.groups()==(who,target)))
        decoded.append((p,ids,who,target))
    results = []
    for j in range(9):
        here = grades[j::9]
        baseline = grades[1::9]
        results.append((sum(here),sum(a and b for a,b in zip(here[::2],here[1::2])),
                        sum(x and not y for x,y in zip(here,baseline)),sum(y and not x for x,y in zip(here,baseline))))
    print("correct/pairs/gained vs BA/lost vs BA",results)
    print("all nine",sum(all(grades[i:i+9]) for i in range(0,900,9)))
    return decoded,results


def devices():
    table = pieces(REP/"pieces.txt")
    (host,a),(phone,b) = [repetition(dev,table) for dev in ("host","phone")]
    assert a==b and [x[0] for x in host]==[x[0] for x in phone]
    assert set(table)=={k for p,ids,_,_ in host+phone for k in p+ids}
    assert [i for i,pair in enumerate(zip(host,phone)) if pair[0]!=pair[1]]==[27,118,135]
    for i in (27,118,135):
        p,ids,who,target = host[i]
        answers = {t.decode(obs[i][1],table) for obs in (host,phone)}
        assert answers=={f"{lead}{who} leaves at {target}." for lead in ("","Bus ")}
    return host


def scores(raw,rows):
    """Rebuild every logged dot product before measuring the four-way differences."""
    assert len(raw)==800*STRIDE and len(rows)==800
    keys = [list(struct.iter_unpack("<64e",raw[i+1536:i+1792])) for i in range(0,len(raw),STRIDE)]
    dots = {}
    for i,(p,_,_,_) in enumerate(rows):
        pos = i*STRIDE
        saved = iter(struct.unpack_from("<48f",raw,pos+1792))
        assert keys[i]==keys[i^8] and p[:71]==rows[i^8][0][:71]
        for n,values in enumerate(struct.iter_unpack("<64f",raw[pos:pos+1536])):
            q = list(map(half,values))
            for donor in range(i&~3,(i&~3)+4):
                for j,key in enumerate(keys[donor]):
                    computed = dot(q,key)
                    assert computed==next(saved),(i,n,donor,j)
                    dots[i,n,donor,j] = computed
        assert not list(saved)
    assert len(dots)==38400
    preference = Counter()
    for i,(p,*_) in enumerate(rows):
        for bit in (1,2):
            present,absent = i&~bit,i|bit
            on,off = rows[present][0],rows[absent][0]
            changes = [j for j in range(len(p)) if on[j]!=off[j]]
            assert len(changes)==1
            pos = changes[0]
            assert pos in (53,61) and on[pos] in (p[71],p[79]) and off[pos] not in (p[71],p[79])
            assert (p[95]==on[pos])==(bit==2)
            for n in range(6):
                if n<4 and p[71+8*(n//2)]!=on[pos]:
                    continue
                def delta(k):
                    slot = int(pos==61)
                    # The file groups four donors with their own timetable.
                    # Their earlier keys agree across the paired timetables.
                    left,right = k&~bit,k|bit
                    assert keys[left][slot]==keys[present][slot] and keys[right][slot]==keys[absent][slot]
                    return dots[k,n,left,slot]-dots[k,n,right,slot]
                d = delta(i)-(delta(i^8) if n<4 else 0)
                preference[n%2+2,(71,79,95)[n//2],bit,(d>0)-(d<0)] += 1
    print(len(dots),"native scores reconstructed; name contrasts",dict(preference))
    return preference


def single(rows,data,table):
    assert len(rows)==800 and len(data)==3200
    seen = {}
    choices = 0
    for j,(i,m,ids,z,exact,pos) in enumerate(data):
        group,slot = divmod(j,16)
        case,mask = (slot,-1) if slot<4 else divmod(slot-4,3)
        assert (i,m)==(4*group+case,mask)
        p,natural,who,clock = rows[i]
        text = t.decode(ids,table)
        assert 2 not in ids and len(z)==2 and all(map(math.isfinite,z))
        field = 75 if p[75]!=p[82] else 77
        cut = field-71+(natural[0]==22531)
        assert len(ids)>cut
        if ids[:cut]==natural[:cut] and ids[cut] in (p[field],p[field+7]):
            assert z[0]!=z[1] and ids[cut]==p[field+7*(z[1]>z[0])]
            choices += 1
        if m<0:
            assert exact==pos==-1 and ids==natural
        else:
            assert exact==(m==0)
            if not m:
                assert exact and pos==-1
            else:
                assert [j for j,(x,y) in enumerate(zip(p,rows[i^m][0])) if x!=y]==[pos]
            if exact:
                assert (ids,z)==seen[i,-1][:2]
        match = re.fullmatch(r"(?:Bus )?([A-Z]) (?:leaves|departs) at (\d\d:\d\d)\.",text)
        seen[i,m] = ids,z,bool(match and match.groups()==(who,clock))
    assert choices==3083 and sum(len(ids) for p,ids,who,clock in rows)*65536==515571712
    assert set(table)=={v for _,_,ids,*_ in data for v in ids}
    stats = []
    for m in (2,1):
        count = Counter()
        for i,(p,own,*_) in enumerate(rows):
            ids,z,ok = seen[i,m]
            other,b,_ = seen[i^m,-1]
            _,a,base = seen[i,-1]
            count["changed"] += other!=own
            count["matched"] += other!=own and ids==other
            count["pairs"] += i<(i^m) and other!=own and ids==other and seen[i^m,m][0]==own
            count["damage"] += other==own and ids!=own
            count["gain"] += ok and not base
            count["loss"] += base and not ok
            count["correct"] += ok
            cut = (5 if p[75]!=p[82] else 7)-(own[0]!=22531)
            if own[:cut]==ids[:cut]==other[:cut]:
                count["aligned"] += 1
                count["same direction"] += (z[0]-z[1]-a[0]+a[1])*(b[0]-b[1]-a[0]+a[1])>0
        stats.append(count)
        print("key",m,dict(count))
    return stats


def ordered(host):
    idx = [i+offset for i in range(0,900,9) for offset in (0,2,4,6,1,3,5,7)]
    inputs = [host[j] for j in idx]
    meta = t.load(KEY/"freeze.json")
    assert meta["idx"]==idx and meta["parent"]==t.sha(REP/"freeze.json")
    assert [[p,ids] for p,ids,_,_ in inputs]==meta["rows"]
    return inputs


def run():
    calibration()
    older = t.RAW/"binding-boundary"
    crossed(t.load(older/"freeze.json")["rows"],(older/"boundary.bin").read_bytes())
    inputs = ordered(devices())
    vectors = (KEY/"one_key.bin").read_bytes()
    assert vectors[:4*STRIDE]==(KEY/"one_key-san.bin").read_bytes()
    scores(vectors,inputs)
    rows = (KEY/"one_key.jsonl").read_bytes().splitlines()
    assert rows[:16]==(KEY/"one_key-san.jsonl").read_bytes().splitlines()
    table = pieces(KEY/"pieces.txt")
    prior = pieces(REP/"pieces.txt")
    assert all(prior[i]==v for i,v in table.items())
    single(inputs,list(map(json.loads,rows)),table)


if __name__=="__main__":
    assert __debug__
    run()
