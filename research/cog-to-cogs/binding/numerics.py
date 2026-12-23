"""Independent byte-level recount of the two ribbon experiments.

Read the physical layouts directly. Reconstruct the decisive rotation,
bound its sine between consecutive alternating sums and compare every
candidate intervention with both complete recorded answers.
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as t

RIBBON = t.RAW/"binding-ribbon"
ROTATE = t.RAW/"binding-rounding"
W = 1024
P = 112
V = 65536
POS = 71
HEAD = 13
PAIR = 14
J = POS*W+HEAD*64+PAIR
Y = POS*W+HEAD*64+25


def one(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def half(x):
    return struct.unpack("<e",struct.pack("<e",x))[0]


def sine(theta,a,b):
    """The next omitted term bounds the error for this 0 < theta < 1."""
    assert 0<theta<1 and 0<a<b and b-a==2**-26
    x = Fraction(theta)
    term = total = x
    for n in range(1,6):
        term *= -x*x/(2*n*(2*n+1))
        total += term
    lo,hi = total,total-term
    # These are strict inequalities in the rationals; no decimal
    # rendering or platform math library chooses the nearer float.
    mid = (Fraction(a)+Fraction(b))/2
    if 2*Fraction(a)-mid<lo<hi<mid:
        return a
    assert mid<lo<hi<2*Fraction(b)-mid
    return b


def residual(buf):
    offset = 0
    result = []
    for step in range(4):
        tensors = []
        for code in [0,-1,-2,-3,-2,-5,-4,-2,-3,*range(1,35)]:
            k,count = struct.unpack_from("<ii",buf,offset)
            offset += 8
            width = P if step==0 and k<31 else 1
            cells = V if k==34 else (width+2 if k==-5 else width)*W
            if k==-3 and len(tensors)==3:
                cells *= 3
            assert k==code and cells==count
            tensors.append(buf[offset:offset+count*4])
            offset += count*4
        result.append(tensors)
    assert offset==20444512
    return result,list(map(json.loads,buf[offset:].splitlines()))


def observed(buf):
    data = memoryview(buf)
    n = 0
    def take(count,fmt="f"):
        nonlocal n
        size = count*struct.calcsize(fmt)
        n += size
        return data[n-size:n].cast(fmt)
    angles = take(P*32*3)
    blocks = []
    for _ in range(2):
        z = {}
        for k in ("q0","q","k0","k"):
            z[k] = take(P*W//(2 if k.startswith("k") else 1))
        z["keys"],z["values"] = take(P*W//2,"H"),take(P*W//2,"H")
        z["attention"] = take(P*W)
        z["bytes"] = take(P*32*34,"B")
        z["tiles"] = [take(234) for _ in range(16)]
        blocks.append(z)
    logits = [take(V).cast("B") for _ in range(4)]
    assert n==5494016
    return angles,blocks,logits,list(map(json.loads,buf[n:].splitlines()))


def diff(a,b):
    assert len(a)==len(b)
    return [i for i,(x,y) in enumerate(zip(a,b)) if x!=y]


def arithmetic(a,b):
    assert [sum(j%3==k for j in diff(a[0],b[0])) for k in range(3)]==[0,16,26]
    i = (POS*32+PAIR)*3
    theta,c,s = a[0][i:i+3]
    angle,cosine,other = b[0][i:i+3]
    assert theta==angle and c==cosine
    nearest = sine(theta,s,other)
    print("sine at",theta,"host",s,"phone",other,"nearest binary32",nearest)
    for ix,(x,y) in enumerate(zip(a[1],b[1])):
        for k in ("q0","k0","values"):
            assert x[k].cast("B")==y[k].cast("B")
        assert diff(x["keys"],y["keys"])==([] if ix else [53774])
        qdiff = [j for j in diff(x["q"],y["q"]) if half(x["q"][j])!=half(y["q"][j])]
        assert qdiff==([J] if ix else [])
        assert diff(x["bytes"],y["bytes"])==([Y//32*34+2+Y%32] if ix else [])
        for block in (x,y):
            for h,detail in enumerate(block["tiles"]):
                start = POS*W+64*h
                assert detail[-64:].cast("B")==block["attention"][start:start+64].cast("B")
    x,y = a[1][1],b[1][1]
    first,second = x["q0"][J],x["q0"][J+32]
    for z,v in ((x,s),(y,other)):
        assert one(first*c-one(second*v))==z["q"][J]
    high,low = half(x["q"][J]),half(y["q"][J])
    assert y["q"][J]==(high+low)/2 and x["q"][J]-y["q"][J]==2**-24
    assert struct.unpack("<H",struct.pack("<e",low))[0]%2==0
    print("query",first,second,"rotated",x["q"][J],y["q"][J],"half",high,low)
    left,right = x["tiles"][HEAD],y["tiles"][HEAD]
    assert diff(left[:80],right[:80])==diff(left[80:160],right[80:160])==[18,29,35,44,49,69]
    assert left[160:165]==right[160:165] and len(diff(left[-64:],right[-64:]))==64
    for z,expected in ((x,116),(y,117)):
        block = z["attention"][Y//32*32:Y//32*32+32]
        scale = one(max(map(abs,block))/127)
        integers = [round(one(val*one(1/scale))) for val in block]
        packed = struct.pack("<e32b",scale,*integers)
        assert packed==z["bytes"][Y//32*34:Y//32*34+34].tobytes()
        assert integers[Y%32]==expected
        print("attention",z["attention"][Y],"scaled",one(z["attention"][Y]*one(1/scale)),"code",expected)


def exchanges(res,rot,answers):
    moved = {1,3,17,20,22,26,27,126,1857}
    a,b = [x[1][1]["attention"] for x in rot]
    arms = [*range(-1,28),126,*[1000+j%W for j in range(Y//32*32,Y//32*32+32) if a[j]!=b[j]]]
    assert len(arms)==62
    for side in range(2):
        obs,rows = res[side]
        assert [row[0] for row in rows]==list(range(-3,34))
        assert [row[0] for row in rot[side][3]]==arms
        for arm,ids,pair,flag,counts in rows:
            donor = arm==-1 or arm>=11
            assert flag==1+donor and ids==answers[side^donor]
            assert pair==res[side^donor][1][0][2]
            assert counts==([[0]*11+[892]+[0]*22]+[[0]*34]*3 if arm==-1 else [])
        for arm,flag,pair,ids in rot[side][3]:
            donor = arm in moved
            assert flag==1+donor and ids==answers[side^donor] and pair==res[side^donor][1][0][2]
        for step,tensors in enumerate(obs):
            buf = tensors[-1]
            assert buf==rot[side][2][step]
            z = memoryview(buf).cast("f")
            assert all(map(math.isfinite,z)) and max(range(V),key=z.__getitem__)==answers[side][step]
            if step==3:
                assert sorted(range(V),key=z.__getitem__,reverse=True)[:2]==[answers[s][3] for s in (side,1-side)]
                assert [z[856],z[7485]]==rows[0][2]
    print("37 residual records and 62 arithmetic records per receiver; donor arms",sorted(moved))


def run():
    assert sys.byteorder=="little"
    meta = t.load(RIBBON/"freeze.json")
    assert meta["prompt"]==t.load(ROTATE/"freeze.json")["prompt"]
    assert t.sha(HERE.parent/"transfer/final.tsv")=="20c80dffc170d7eb67cd70b3a75e0fd0eca039837c847e2ebf1433be3e6e76c2"
    pieces = t.vocab("../transfer/final.tsv")
    assert pieces[meta["prompt"][POS]]==b"\n"
    answers = []
    for device in ("host","phone"):
        saved = t.load(t.RAW/"transfer-final"/device/"90-stream.json")
        trace = saved["trace"]
        assert trace["ids"]==meta[device] and trace["prompt"]==meta["prompt"]
        assert t.decode(trace["ids"],pieces).encode().hex()==trace["draft"]
        assert saved["reply"]["response"]=="9 metres"
        answers.append(meta[device])
    for path in (RIBBON,ROTATE):
        assert (path/"san.raw").read_bytes()==(path/"host.raw").read_bytes()
    res = [residual((RIBBON/k).read_bytes()) for k in ("cross.raw","phone.raw")]
    rot = [observed((ROTATE/k).read_bytes()) for k in ("cross.raw","phone.raw")]
    for step,(x,y) in enumerate(zip(res[0][0],res[1][0])):
        first = next(j for j,(a,b) in enumerate(zip(x,y)) if a!=b)
        assert first==(25 if step else 19)
        if step==0:
            pos = diff(memoryview(x[first]).cast("I"),memoryview(y[first]).cast("I"))
            assert len(pos)==892 and {j//W for j in pos}=={POS}
        assert len(diff(memoryview(x[-1]).cast("I"),memoryview(y[-1]).cast("I")))==V-(step==0)
    arithmetic(*rot)
    exchanges(res,rot,answers)


if __name__=="__main__":
    assert __debug__
    run()
