"""Rebuild pooled credits from blank, then check every frozen readout."""
from array import array
from collections import Counter, defaultdict
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from measure import ARMS, HERE, PARENT, verify
from reconstruct import Reader, suffixes
from replay import NONE, RESET, block
from stream import digest, load, save

EVENT=struct.Struct("<12I")


def relation(a,b):
    return (a>b)+2*(b>a)+4*(a>1)+8*(b>1)+16*(a==0)+32*(b==0)


def recall(h,p):
    """Earlier responses grouped by the probe, irrespective of content."""
    if h[-1]==NONE:
        return NONE,0,0
    best=(0,0)
    for j in range(1,len(p)-1):
        if h[j]!=h[-1] or h[j+1]==NONE:
            continue
        n=1
        while n<j and h[j-n]!=NONE and h[j-n]==h[-1-n]:
            n+=1
        best=max(best,(n,j+1))
    n,k=best
    return (h[k] if k else NONE),n,k


class Replay:
    def __init__(self,m):
        self.m=m
        n=len(m.obs.cells)//8
        self.visits,self.peak,self.best=(array("I",[0])*n for _ in range(3))
        self.counts={}
        self.first={}
        self.credit=defaultdict(lambda:[0,0])
        self.comparisons=self.decisive=0

    def predict(self,h,p,local,gap,mask,log=None):
        self.pending=[]
        nodes=[]
        for _,node in suffixes(self.m.obs,h):
            if not self.visits[node]:
                break
            nodes.append(node)
            if self.peak[node]==self.visits[node]:
                break

        def count(node,y):
            return self.counts.get((node<<32)|y,0)

        def compare(role,a,b,n,length=0):
            if a==b or b==NONE:
                return a
            if a==NONE:
                return b if mask&role else a
            if role!=1:
                while n>1 and not (count(nodes[n-1],a) or count(nodes[n-1],b)):
                    n-=1
            node=nodes[n-1]
            total=self.visits[node]
            x,y=count(node,a),count(node,b)
            probe=nodes[0]
            root=relation(count(probe,a),count(probe,b))
            broad=role+8*relation(x,y)+512*root
            broad+=32768*(a in h[1:len(p)])+65536*(b in h[1:len(p)])
            broad+=131072*(n>1)+262144*(self.peak[node]==total)+524288*(length>1)
            fine=sum(v.bit_length()*64**i for i,v in enumerate((total,x,y,n,length)))
            self.pending.append((broad,fine,a,b))
            specific=self.credit.get((broad,fine),(0,0))
            pooled=self.credit.get((broad,0),(0,0))
            left,right=specific if abs(specific[0]-specific[1])>=2 else pooled
            pick=b if mask&role and (mask&8 or right-left>=2) else a
            if log is not None:
                log.append(dict(role=role,incumbent=a,proposal=b,depth=n,counts=[x,y,total],
                                specific=specific,pooled=pooled,choice=pick))
            return pick

        selected=local
        depth=0
        for n,node in enumerate(nodes[1:],2):
            choice=compare(1,selected,self.best[node],n)
            if choice!=selected:
                depth=n
            selected=choice
        after=compare(2,selected,gap[0],len(nodes))
        b,length,j=recall(h,p)
        chosen=compare(4,after,b,len(nodes),length)
        return local,selected,gap[0],after,b,chosen,gap[1],gap[2],length,j,depth,len(self.pending)

    def observe(self,h,y,t):
        for broad,fine,a,b in self.pending:
            self.comparisons+=1
            if y in (a,b):
                self.decisive+=1
                for key in ((broad,fine),(broad,0)):
                    self.credit[key][int(y==b)]+=1
        # Use the final topology only for storage. Count each event on all
        # suffixes from its first occurrence; hide descendants of a unanimous
        # node at prediction time. No occurrence redistribution is needed.
        for _,k in suffixes(self.m.obs,h):
            self.visits[k]+=1
            address=(k<<32)|y
            n=self.counts.get(address,0)+1
            self.counts[address]=n
            if n==1:
                self.first[address]=t
            if n>self.peak[k] or (n==self.peak[k] and
                    self.first[address]<self.first[(k<<32)|self.best[k]]):
                self.best[k]=y
                self.peak[k]=n


def learn(reader,base,run):
    previous=memoryview((base/"run/local/commitments.bin").read_bytes()).cast("I")[4::6]
    labels=memoryview((base/"tape/train.bin").read_bytes()).cast("I")
    gap,source=(array("I",[NONE])*(len(labels)+1) for _ in range(2))
    reports=(base/"run/reports.bin").read_bytes()
    for t,_,_,y,s in struct.iter_unpack("<5I",reports):
        gap[t],source[t]=y,s
    choices=EVENT.iter_unpack((run/"choices.bin").read_bytes())
    h,p=[RESET[0]],[RESET[1]]
    stages=defaultdict(Counter)
    for t,(local,y,d) in enumerate(zip(previous,labels,choices,strict=True),1):
        age=len(h)-1-h.index(source[t]) if source[t]!=NONE else 0
        assert reader.predict(h,p,local,(gap[t],source[t],age),7)==d, t
        for name,i,j in (("match",1,0),("gap",3,1),("binding",5,3)):
            if d[i]!=d[j]:
                stages[name]["changed"]+=1
                stages[name]["gains"]+=d[i]==y
                stages[name]["losses"]+=d[j]==y
        reader.observe(h,y,t)
        if y:
            h.append(y)
            p.append(local)
        else:
            h,p=[RESET[0]],[RESET[1]]
    assert reader.best[1:]==array("I",reader.m.obs.cells[10::8])
    assert reader.peak[1:]==array("I",reader.m.obs.cells[11::8])
    with (base/"run/local/observed.bin").open("rb") as f:
        edges=block(f,4)
        assert len(edges)==4*(len(reader.counts)+1)
        for k,y,n,t in struct.iter_unpack("<4I",edges[4:]):
            key=(k<<32)|y
            assert n==reader.counts[key] and t==reader.first[key]
    del reader.first
    with (run/"credit.bin").open("rb") as f:
        credit={(k,i):[a,b] for k,i,a,b in struct.iter_unpack("<4I",block(f,4))}
        assert not f.read(1) and credit==reader.credit
    return dict(events=len(labels),trials=reader.comparisons,decisive=reader.decisive,
                written=len(credit)),stages


def split(raw):
    row=[]
    for x in memoryview(raw).cast("I"):
        if x:
            row.append(x)
        else:
            yield row
            row=[]
    assert not row


def decode(reader,base,out,arm,examples):
    mask=ARMS[arm]
    m=reader.m
    forced=EVENT.iter_unpack((out/f"{arm}-forced.bin").read_bytes())
    generated=EVENT.iter_unpack((out/f"{arm}-free.bin.trace").read_bytes())
    binary=iter(memoryview((out/f"{arm}-free.bin").read_bytes()).cast("I"))
    words=load(base/"tape/vocab.json")
    c=Counter()
    for i,row in enumerate(split((out/"forced.bin").read_bytes()),1):
        h,p=[RESET[0]],[RESET[1]]
        for j,y in enumerate((*row,0)):
            log=None
            if mask==7 and (i,j) in ((159,122),(203,109),(1730,223),(3007,41)):
                log=examples[f"{i}:{j}"]=[]
            local=m.local(h,p)[4]
            d=reader.predict(h,p,local,m.gap(h,len(p)),mask,log)
            assert d==next(forced),(i,j)
            c["forced"]+=1
            if y==NONE or (y and words[y].encode().strip()):
                c["correct"]+=y!=NONE and d[5]==y
                c["text"]+=1
            h.append(y)
            p.append(local)
    for row in split((out/"free.bin").read_bytes()):
        h,p=[RESET[0]],[RESET[1]]
        for x in row:
            p.append(m.local(h,p)[4])
            h.append(x)
        n=len(h)
        depth=max(reader.m.obs.depth,n)
        visited={}
        while True:
            emitted=len(h)-n
            key=(tuple(h[-depth:]),min(emitted,depth))
            if key in visited:
                status,entry=2,visited[key]
                break
            visited[key]=emitted
            d=reader.predict(h,p,m.local(h,p)[4],m.gap(h,n),mask)
            assert d==next(generated)
            c["trace"]+=1
            if d[5] in (0,NONE):
                status,entry=int(d[5]==NONE),0
                break
            h.append(d[5])
        assert [next(binary) for _ in range(5)]==[status,entry,0,emitted,0]
        assert all(next(binary)==y for y in h[n:])
        c["responses"]+=1
        c["emitted"]+=emitted
        c[("end","missing","cycle")[status]]+=1
    assert all(next(it,None) is None for it in (forced,generated,binary))
    return c


def run(base,root,target):
    folder,out=root/"run",root/"eval"
    seal=verify(base,folder)
    reader=Replay(Reader(base))
    training,stages=learn(reader,base,folder)
    assert all(seal["training"][k]==v for k,v in training.items())
    print("Training",training,flush=True)
    result=load(out/"validation.json")
    assert result["inputs"]["reader"]==digest(HERE/"measure.py")
    assert result["inputs"]["sealed"]==digest(folder/"sealed.json")
    for n,sha in result["recordings"].items():
        assert sha==digest(out/n)
    checks,examples={},{}
    for arm in ARMS:
        c=checks[arm]=decode(reader,base,out,arm,examples)
        scores=result["forced"]["scores"][arm]
        free=result["free"][arm]
        assert c["forced"]==scores["all"]["total"] and c["correct"]==scores["text"]["correct"]
        assert c["text"]==scores["text"]["total"] and c["responses"]==result["prompts"]
        assert c["emitted"]==free["counts"]["emitted"] and all(c[k]==v for k,v in free["status"].items())
        print(arm,c,flush=True)
    save(target,dict(training=training,stages=stages,decisions=checks,examples=examples,
                     reader=digest(Path(__file__)),common=digest(PARENT/"reconstruct.py"),
                     validation=digest(out/"validation.json")))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=4:
        sys.exit("python -IB replay_choices.py CONSEQUENCES ATTENTION NEW_RECEIPT")
    run(*map(Path,sys.argv[1:]))
