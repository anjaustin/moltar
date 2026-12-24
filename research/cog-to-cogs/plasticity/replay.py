"""Check recorded learning and decoding by a second method on the same data.

The final address graph is used only as an index. Count every suffix on its
first occurrence. Hide the child until its parent has two outcomes. This
avoids the native trainer's occurrence redistribution entirely.
"""
from array import array
from collections import Counter
from pathlib import Path
import json
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ARMS, verify
from stream import digest, load, records, save
from control import D, U, controller, simulate, writable

NONE = 2**32-1
RESET = (0, NONE-1)
EVENT = struct.Struct("<6I")


def rules(enabled):
    # Ordinary reads, separate D pulses and the original controller. Do
    # not consume the generated C++ truth table or the composed program.
    circuit = controller()
    read, learn = {}, {}
    todo = {0}
    while todo:
        s = todo.pop()
        read[s] = U.query(s)
        for left in (0,1):
            correct = read[s] == left
            t = D.run(s).state
            if correct and writable(s):
                t = D.run(t).state
            if enabled and correct == writable(s):
                t = simulate(circuit,t)[-1].bits
            learn[s,left] = t
            if t not in read:
                todo.add(t)
    return read,learn


def block(f, stride):
    n, = struct.unpack("<Q",f.read(8))
    data = memoryview(f.read(n*stride*4)).cast("I")
    assert len(data)==n*stride
    return data


class Bank:
    def __init__(self,f):
        self.depth, = struct.unpack("<I",f.read(4))
        self.cells = a = block(f,8)
        self.links = {(a[i]<<32)|a[i+1]:i//8 for i in range(8,len(a),8)}
        assert len(self.links)+1==len(a)//8

    def frozen(self, history, read):
        key = 0
        base = chosen = NONE
        for x in reversed(history):
            key = self.links.get((key<<32)|x)
            if not key:
                break
            candidate = self.cells[8*key+2]
            if base == NONE:
                base = chosen = candidate
            elif not read[self.cells[8*key+5]]:
                chosen = candidate
        return base,chosen

    def training(self, folder, side, tape, log, read, learn):
        name = ("observed","prior")[side]
        with (folder/(name+".bin")).open("rb") as f:
            edges = block(f,4)
            previous = block(f,1)
            assert not f.read(1)
        index = {(edges[i]<<32)|edges[i+1]:i//4 for i in range(4,len(edges),4)}
        assert len(index)+1==len(edges)//4
        size = len(self.links)+1
        count = array("I",[0])*(len(index)+1)
        visits, leader, switch, last = (array("I",[0])*size for _ in range(4))
        history = []
        x = RESET[side]
        height = 0
        for i,y in enumerate(tape,1):
            history.append(x)
            visible = True
            base = answer = NONE
            parent = 0
            for depth,signal in enumerate(reversed(history),1):
                node = self.links[(parent<<32)|signal]
                best = leader[node]
                # Only information available immediately before event i.
                if visible and best:
                    proposal = edges[4*best+1]
                    state = switch[node]
                    if not parent:
                        base = answer = proposal
                    elif answer != proposal:
                        incumbent = answer
                        if not read[state]:
                            answer = proposal
                        if y in (incumbent,proposal):
                            switch[node] = learn[state,int(y==incumbent)]
                visible = visible and visits[node]>count[best]
                e = index[(node<<32)|y]
                if not count[e]:
                    assert edges[4*e+3]==i
                count[e]+=1
                visits[node]+=1
                if count[e]>count[best] or (count[e]==count[best] and edges[4*e+3]<edges[4*best+3]):
                    leader[node]=e
                parent=node
                if not self.cells[8*node+6]:
                    break
            height=max(height,depth)
            assert (base,answer)==tuple(log[(i-1)*6+side*2:(i-1)*6+side*2+2])
            assert previous[i]==last[node]
            last[node]=i
            if not y:
                history.clear()
                x=RESET[side]
            else:
                x=y if not side else log[(i-1)*6+4]
        assert height==self.depth and count==array("I",edges[2::4])
        for node in range(1,size):
            e=leader[node]
            assert e and node==edges[e*4]
            mixed=visits[node]>count[e] and self.cells[node*8+1]!=RESET[side]
            assert tuple(self.cells[node*8+2:node*8+8])==(
                edges[4*e+1],count[e],edges[4*e+3],switch[node],mixed,last[node])
        return dict(addresses=size-1,edges=len(index),depth=height,forecasts=len(tape))


def bridge_training(tape, log, read, learn, final):
    bridge = {}
    k = RESET
    hits = changed = 0
    for i,y in enumerate(tape):
        _,a,_,b,p,s = log[6*i:6*i+6]
        assert bridge.get(k,0)==s
        guess = b if a==NONE else a if b==NONE or read[s] else b
        assert guess==p
        hits+=p==y
        if a!=b and NONE not in (a,b) and y in (a,b):
            t=learn[s,int(y==a)]
            if s!=t:
                bridge[k]=t
            changed+=read[t]!=read[s]
        k=(y,p) if y else RESET
    assert bridge==final
    return dict(events=len(tape),hits=hits,changed=changed,addresses=len(final))


def decode(rows, words, vocab, path, mode, banks, bridge, read, edges, train):
    def predict(history):
        f,a=banks[0].frozen(history[0],read)
        g,b=banks[1].frozen(history[1],read)
        s=bridge.get((history[0][-1],history[1][-1]),0)
        p=b if a==NONE else a if b==NONE or read[s] else b
        return f,a,g,b,p,s

    counts, route = Counter(), Counter()
    forced = EVENT.iter_unpack((path/(mode+"-forced.bin")).read_bytes())
    responses = iter(map(json.loads,(path/(mode+"-free.jsonl")).read_bytes().splitlines()))
    endings = Counter()
    depth = max(b.depth for b in banks)
    for row,text in enumerate(rows,1):
        hist = [[RESET[0]],[RESET[1]]]
        parts = text.split(b" ") if text else []
        for unit in (*parts,None):
            f,a,g,b,p,s = predict(hist)
            assert (f,a,g,b,p,s)==next(forced)
            counts["steps"]+=1
            y=vocab.get(unit,NONE)
            if unit and unit.strip():
                hit=y!=NONE and y==p
                counts["text"]+=1
                counts["text_hits"]+=hit
                if a==NONE:
                    route["absent"]+=1
                    route["recovered"]+=hit
                elif p!=a:
                    route["overrides"]+=1
                    route["gains"]+=hit
                    route["losses"]+=y==a
                    route["new_edge_hits"]+=hit and (hist[0][-1],y) not in edges
            hist[0].append(y)
            hist[1].append(p)
        m=list(re.finditer(rb"\S+",text))
        if len(m)<=8:
            continue
        item=next(responses)
        prefix=text[:m[7].end()]
        assert (item["row"],item["prompt"].encode())==(row,prefix)
        n=len(prefix.split(b" "))+1
        history=[h[:n] for h in hist]
        seen, emission = {}, []
        while True:
            key=tuple(tuple(h[-depth:]) for h in history)
            if key in seen:
                assert item["status"]=="cycle" and item["cycle_entry"]==seen[key]
                break
            seen[key]=len(emission)
            p=predict(history)[4]
            if p in (0,NONE):
                assert item["status"]==("end" if p==0 else "missing")
                break
            emission.append(words[p])
            for h in history:
                h.append(p)
        generated=b"".join(b" "+w for w in emission)
        assert generated==item["generated"].encode() and len(emission)==item["emitted_units"]
        counts["responses"]+=1
        counts["emitted"]+=len(emission)
        counts["body_prompts"]+=not text.lstrip().startswith(b"=")
        counts["targets_with_alphanumeric"]+=any(c.isalnum() for c in text[len(prefix):].decode())
        if item["status"]=="end":
            if len(emission)>=8:
                endings[b" ".join(emission[-8:])]+=1
            if prefix+generated==text:
                counts["exact"]+=1
                counts["exact_body"]+=not text.lstrip().startswith(b"=")
                counts["exact_with_alphanumeric"]+=any(c.isalnum() for c in generated.decode())
    assert next(forced,None) is None and next(responses,None) is None
    suffix,hits=endings.most_common(1)[0]
    return dict(checks=counts,prior=route,common_last_eight=dict(
        suffix=suffix.decode(),responses=hits,train_endings=sum(t.endswith(b" "+suffix) for t in train)))


def run(directory,base,out):
    frozen=verify(base/"tape",base/"run")
    evaluation=load(base/"eval/validation.json")
    assert evaluation["inputs"]["sealed"]==digest(base/"run/sealed.json")
    for name,sha in evaluation["recordings"].items():
        assert digest(base/"eval"/name)==sha
    train=records(directory,"train")
    rows=records(directory,"validation")
    words=[None]+[w.encode() for w in load(base/"tape/vocab.json")[1:]]
    vocab={w:i for i,w in enumerate(words)}
    tape=memoryview((base/"tape/train.bin").read_bytes()).cast("I")
    actual=array("I")
    for text in train:
        if text:
            actual.extend(vocab[w] for w in text.split(b" "))
        actual.append(0)
    assert actual==tape
    edges=set(zip([0,*actual],actual))
    output={}
    for name,enabled in ARMS.items():
        folder=base/"run"/name
        log=memoryview((folder/"commitments.bin").read_bytes()).cast("I")
        read,learn=rules(enabled)
        with (folder/"model.bin").open("rb") as f:
            banks=[Bank(f),Bank(f)]
            bridge={(a,b):s for a,b,s in struct.iter_unpack("<III",block(f,3))}
            assert not f.read(1)
        report=output[name]={}
        report["bridge"]=bridge_training(tape,log,read,learn,bridge)
        assert report["bridge"]["hits"]==frozen["runs"][name]["stats"]["online_hits"]
        for i,bank in enumerate(banks):
            result=bank.training(folder,i,tape,log,read,learn)
            report[("observed","prior")[i]]=result
            print(name,i,result,flush=True)
        report["validation"]=decode(rows,words,vocab,base/"eval",name,banks,bridge,read,edges,train)
        assert report["validation"]["checks"]["text_hits"]==evaluation["forced"]["scores"][name]["text"]["correct"]
        print(name,report["validation"],flush=True)
        del banks,bank,bridge
    save(out,dict(replay=digest(Path(__file__)),validation=digest(base/"eval/validation.json"),runs=output))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=4:
        sys.exit("python -IB replay.py DATASET_DIR EXPERIMENT_DIR NEW_RECEIPT")
    run(*map(Path,sys.argv[1:]))
