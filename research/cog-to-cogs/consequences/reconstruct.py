"""Reconstruct paths from training and read suffixes and earlier cues on demand.

There are no persistent path activations or waiting registers in this reader.
It recomputes their effects from the history at each clock.
"""
from array import array
from collections import Counter
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from score import ARMS, DECISION, HERE, LOCAL, verify
from stream import digest, load, records, save
from replay import Bank, NONE, RESET, block, rules

DEC = struct.Struct("<16I")


def receipts(base):
    frozen=verify(base/"tape",base/"run")
    result=load(base/"eval/validation.json")
    assert result["inputs"]["sealed"]==digest(base/"run/sealed.json")
    assert result["inputs"]["reader"]==digest(HERE/"score.py")
    for name,sha in result["recordings"].items():
        assert sha==digest(base/"eval"/name)
    return frozen,result


def suffixes(bank,history):
    node=0
    for length,x in enumerate(reversed(history),1):
        node=bank.links.get((node<<32)|x)
        if not node:
            break
        yield length,node


class Reader:
    def __init__(self,base):
        self.read,_=rules(True)
        with (base/"run/local/model.bin").open("rb") as f:
            self.obs,self.prior=Bank(f),Bank(f)
            self.bridge={(x,p):s for x,p,s in struct.iter_unpack("<3I",block(f,3))}
            assert not f.read(1)
        with (base/"run/states.bin").open("rb") as f:
            self.paths,self.replies,self.support,self.contacts=(block(f,k) for k in (3,4,2,10))
            assert not f.read(1)
        self.index={}
        for i,(s,x,*_) in enumerate(struct.iter_unpack("<10I",self.contacts),1):
            self.index[x,s]=i
        assert len(self.index)*10==len(self.contacts)
        self.reverse={}
        self.valid=set()

    def check_paths(self,tape):
        """Map forward paths back to distinct local suffixes. Recount from raw IDs."""
        links={}
        for i,(parent,x,r) in enumerate(struct.iter_unpack("<3I",self.paths)):
            if i:
                assert parent<i and x and (parent,x) not in links
                links[parent,x]=i
        reached=set()
        ids=set()
        depth=0
        a=self.obs.cells
        for k in range(1,len(a)//8):
            parent=a[8*k]
            if not a[8*k+1] or not a[8*parent] or not (a[8*k+6] or a[8*k+3]>1):
                continue
            i,node,n=0,k,0
            while node:
                i=links[i,a[8*node+1]]
                reached.add(i)
                node=a[8*node]
                n+=1
            depth=max(depth,n)
            r=self.paths[3*i+2]
            assert r and r not in ids
            ids.add(r)
            self.reverse[k]=i
        assert len(reached)==len(links) and ids==set(range(1,len(self.replies)//4))
        assert sum(bool(r) for r in self.paths[2::3])==len(ids)
        del links,reached,ids
        common=Counter()
        counts={}
        history=[]
        for t,y in enumerate(tape,1):
            if history:
                common[history[-1],y]+=1
            for n,node in suffixes(self.obs,history):
                path=self.reverse.get(node)
                if path:
                    r=self.paths[3*path+2]
                    e=counts.setdefault((r,y),[0,t,history[-1]])
                    e[0]+=1
            if y:
                history.append(y)
            else:
                history.clear()
        assert not history
        best={}
        for (r,y),(count,first,x) in counts.items():
            quality=(count,common[x,y],-first,y)
            best[r]=max(quality,best.get(r,()))
        for i,y in struct.iter_unpack("<2I",self.support):
            assert (i,y) in counts
            self.valid.add((i,y))
        assert len(self.valid)==len(counts)==len(self.support)//2
        assert len(best)==len(self.reverse)
        for r,(n,g,t,y) in best.items():
            assert list(self.replies[4*r:4*r+4])==[y,n,g,-t]
        return dict(forward_states=len(self.paths)//3-1,responses=len(best),
                    response_edges=len(counts),depth=depth)

    def gap(self,h,seen,ignore=0):
        best=()
        val=(NONE,NONE,0,0)
        # seen includes the row marker. Stop at the last *external* position
        # with at least one signal between it and the current probe.
        for j in range(1,min(seen,len(h)-2)):
            i=self.index.get((h[-1],h[j]))
            if not i or i==ignore:
                continue
            y,w,l=self.contacts[10*i-8:10*i-5]
            if (w,-l)>best:
                best=w,-l
                val=y,h[j],len(h)-1-j,i
        return val

    def local(self,h,prior):
        f,a=self.obs.frozen(h,self.read)
        if len(h)!=len(prior):
            return f,a,NONE,NONE,a,0
        g,b=self.prior.frozen(prior,self.read)
        gate=self.bridge.get((h[-1],prior[-1]),0)
        p=b if a==NONE else a if b==NONE or self.read[gate] else b
        return f,a,g,b,p,gate

    def review(self,path,candidate,freq):
        r=self.paths[3*path+2]
        if r and (r,candidate) not in self.valid and (self.replies[4*r+1]>1 or candidate!=freq):
            return self.replies[4*r]
        return NONE

    def predict(self,h,prior,mask,ignore=0):
        local=self.local(h,prior)
        gap=self.gap(h,len(prior),ignore)
        candidate=gap[0] if mask&2 and gap[3] else local[4]
        # Walk from shortest to longest. The last qualifying review prevails.
        review=(0,0,0,NONE,0)
        for n,node in suffixes(self.obs,h):
            path=self.reverse.get(node)
            if path:
                y=self.review(path,candidate,local[0])
                if y!=NONE:
                    review=path,n,int(len(h)-n<len(prior)),y,0
        winner=review[3] if mask&1 and review[0] else candidate
        return (*local,*gap,*review,winner)


def decode(m,base,rows,words,vocab,sep,arm):
    mask=ARMS[arm]
    folder=base/"eval"
    forced=DEC.iter_unpack((folder/f"{arm}-forced.bin").read_bytes())
    generated=DEC.iter_unpack((folder/f"{arm}-free.bin.trace").read_bytes())
    tape=iter(memoryview((folder/"forced.bin").read_bytes()).cast("I"))
    prompts=iter(memoryview((folder/"free.bin").read_bytes()).cast("I"))
    binary=iter(memoryview((folder/f"{arm}-free.bin").read_bytes()).cast("I"))
    counts=Counter()
    for row,text in enumerate(rows,1):
        h,p=[RESET[0]],[RESET[1]]
        for part in (*(text.split(sep) if text else []),None):
            d=m.predict(h,p,mask)
            assert d==next(forced)
            y=vocab.get(part,NONE)
            assert y==next(tape)
            counts["forced"]+=1
            if part and part.strip():
                counts["text"]+=1
                counts["correct"]+=y!=NONE and d[-1]==y
            h.append(y)
            p.append(d[4])
        matches=list(re.finditer(rb"\S+",text))
        if len(matches)<=8:
            continue
        prefix=text[:matches[7].end()]
        n=len(prefix.split(sep))+1
        h,p=h[:n],p[:n]
        assert all(next(prompts)==v for v in (*h[1:],0))
        counts["responses"]+=1
        visited={}
        while True:
            emitted=len(h)-n
            key=(tuple(h[-m.obs.depth:]),min(m.obs.depth,emitted))
            if key in visited:
                status,entry=2,visited[key]
                break
            visited[key]=emitted
            d=m.predict(h,p,mask)
            assert d==next(generated)
            counts["trace"]+=1
            if d[-1] in (0,NONE):
                status,entry=int(d[-1]==NONE),0
                break
            h.append(d[-1])
        assert [next(binary) for _ in range(5)]==[status,entry,0,emitted,0]
        assert all(next(binary)==v for v in h[n:])
        suffix=b"".join(sep+words[x] for x in h[n:])
        counts["emitted"]+=emitted
        counts[("end","missing","cycle")[status]]+=1
        counts["exact"]+=not status and prefix+suffix==text
    assert all(next(it,None) is None for it in (forced,generated,tape,prompts,binary))
    return counts


def reconstruct(directory,base,out):
    seal,result=receipts(base)
    sep=bytes.fromhex(seal["tape"]["separator"])
    words=[None]+[s.encode() for s in load(base/"tape/vocab.json")[1:]]
    vocab={w:i for i,w in enumerate(words)}
    tape=array("I")
    for row in records(directory,"train"):
        if row:
            tape.extend(vocab[w] for w in row.split(sep))
        tape.append(0)
    assert tape.tobytes()==(base/"tape/train.bin").read_bytes()
    rows=records(directory,"validation")
    m=Reader(base)
    paths=m.check_paths(tape)
    assert all(seal["learning"][k]==v for k,v in paths.items())
    print("Paths",paths,flush=True)
    checks={}
    for name in ARMS:
        c=checks[name]=decode(m,base,rows,words,vocab,sep,name)
        forced=result["forced"]["scores"][name]
        free=result["free"][name]
        assert c["forced"]==forced["all"]["total"] and c["text"]==forced["text"]["total"]
        assert c["correct"]==forced["text"]["correct"] and c["responses"]==result["prompts"]
        assert all(c[k]==v for k,v in free["status"].items())
        assert all(c[k]==free["counts"][k] for k in ("exact","emitted"))
        print(name,c,flush=True)
    save(out,dict(paths=paths,decisions=checks,validation=digest(base/"eval/validation.json"),
                  reader=digest(Path(__file__)),common=digest(LOCAL/"replay.py")))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=4:
        sys.exit("python -IB reconstruct.py DATASET EXPERIMENT NEW_RECEIPT")
    reconstruct(*map(Path,sys.argv[1:]))
