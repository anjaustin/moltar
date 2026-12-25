"""One frozen learned address and one full LFM2 context. Host diagnostic.

RAW: After observing that the existing CoQA word votes identify positions
missed by its sentence vote, take the strongest opening across sentences.
The original one-bit reader computes it before LFM2 runs. No training.

NODES: Require the sentence containing that position to agree with native
ColBERT. Convert the word address to the covering GGUF token by byte offsets.
MEM indexes the external source once. GEN has private mutable state only.
If the most recent generated ID precedes the learned address and several
source positions, and LFM2 proposes a successor observed at one of them,
enter that set. Use the learned position's ID. Keep just those occurrences
that agree with the emitted ID and follow them together. The first unique
position, a departure from the set or the end of the source finishes the
read. Never re-enter it. LFM2 always decides whether to end. With two
occurrences it can replace at most one token: differing IDs separate them; with
more than two candidates further changes are possible. No entity, subject,
time, numeric pattern or label is wired in. Every emitted token goes back
through the generator's full attention and convolution state.

REFLECT: (1) Drop the private set after just the first matching read.
(2) Remove the ColBERT agreement condition. (3) Replace the learned choice
with the first member of the same activated set. Keep the baseline and every
original two-source case, including the negative destination control.

SYNTHESIZE: Compare complete natural answers, gains, losses, all swapped
pairs and all presentations. No alteration to the generator, source memory,
test cases or grading. No fixed length, answer key or postprocessing.
"""
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path
import re
import subprocess
import os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from together import HERE,B,SRC,sha,save,get,vocab,verify,data,GEN,Circuit,bits,number,source_switch
from judge import plan

def wiring(width):
    # Inputs are raw postings, recalled IDs, and feedback from the last tick.
    # There is a separate lane for each occurrence, including equal words.
    # These banks are fixed for a given input width.
    c=Circuit(5*width+5+16+16*width)
    def group(i):return c.pins[i*width:(i+1)*width]
    before,greedy,last,address,allowed=[group(i)for i in range(5)]
    live,done,one,first,enable=c.pins[5*width:5*width+5]
    raw=c.pins[5*width+5:]
    main=raw[:16]
    mem=[raw[j:j+16] for j in range(16,len(raw),16)]
    def OR(a,b):
        return c.XOR(c.XOR(a,b),c.AND(a,b))
    def anyof(v):
        v=list(v)
        while len(v)>1:
            v=[OR(x,y) for x,y in zip(v[::2],v[1::2])]+(v[-1:] if len(v)%2 else [])
        return v[0]
    def conj(a,b):
        return tuple(c.AND(i,j) for i,j in zip(a,b,strict=True))
    def advance(x):
        return (0,*x[:-1])
    pool=c.select(live,last,advance(before))
    both=anyof(conj(pool,address))
    other=anyof(conj(pool,[c.NOT(z) for z in address]))
    ready=c.AND(enable,c.AND(c.NOT(done),c.AND(both,other)))
    hit=c.AND(ready,anyof(conj(pool,greedy)))
    # Negative control: keep the same activation test and change only the
    # address that wins at entry. First on the second and later steps would
    # overwrite the carried address, so that signal is gated by NOT live.
    earliest=[]
    seen=0
    for z in pool:
        earliest.append(c.AND(z,c.NOT(seen)))
        seen=OR(seen,z)
    pos=c.select(c.AND(first,c.NOT(live)),earliest,address)
    want=tuple(anyof(conj(pos,[v[k]for v in mem]))for k in range(16))
    out=c.select(hit,want,main)
    def equal(x,y):
        return c.NOT(anyof(c.XOR(a,b)for a,b in zip(x,y)))
    kept=conj(pool,[equal(v,out)for v in mem])
    more=anyof(conj(kept,[c.NOT(z)for z in pos]))
    carry=c.AND(hit,c.AND(more,c.NOT(one)))
    closed=OR(done,c.AND(OR(live,hit),c.NOT(carry)))
    c.outputs=(*out,hit,carry,closed,*conj(advance(kept),allowed),
               *c.select(hit,advance(pos),address))
    return c

def proposals():
    root=HERE/'opening'
    assert sha(root/'records.json')=='a2b7bfe8a433fb3f0eed535ee1781eccb3daf84f6524962e1e770c95d4b60a1f'
    assert all(sha(root/n)==v for n,v in get(root/'records.json').items())
    cases=get(HERE/'run/cases.json')
    records,_=plan()
    p={}
    for name,xs in [('time',[(i,d) for i,(q,d) in enumerate(cases)]),
                    ('contrast',[(z['i'],z['docs'])for z in records])]:
        for (i,docs),line in zip(xs,(root/f'cells-{name}.txt').read_text().splitlines(),strict=True):
            _,at,k=map(int,line.split())
            word=list(re.finditer(r'\w+|[^\w\s]',docs[at].lower()))[k]
            assert docs[at].isascii()
            p[name,i]=(at,word.start(),word.end())
    return p

def prepare():
    rows,known=data()
    table=vocab()
    starts=proposals()
    r=source_switch()
    entries=[]
    for panel,i,p,views,support,scores in rows:
        sel,=r.run(bits(scores[0],26)+bits(scores[1],26)+(0,))
        at,start,end=starts['contrast' if panel=='relations' else 'time',i]
        doc=support[at]
        offset=0
        addr=[]
        for j,t in enumerate(doc):
            b=offset+len(table[t][1])
            if offset<=start<b:
                addr.append(j)
            offset=b
        assert len(addr)==1 and end<=offset
        entries.append((panel,i,p,doc,addr[0],int(at==sel)))
    return entries,known

def run(lab,out):
    meta=verify(HERE/'run')
    assert sha(lab/GEN)==meta['models'][GEN]
    assert all(sha(lab/'native-build/bin'/n)==h for n,h in meta['libs'].items())
    entries,known=prepare()
    out.mkdir()
    net={n:wiring(n) for n in {len(d)for _,_,_,d,_,_ in entries}}
    save(out/'inputs.json',entries)
    save(out/'freeze.json',dict(code=sha(__file__),inputs=sha(out/'inputs.json'),parent=sha(HERE/'run/freeze.json'),
        opening=sha(HERE/'opening/records.json'),pulse=sha(SRC/'generation/pulse.py'),step=sha(HERE/'step'),
        access=sha(HERE/'together.py'),net={k:c.size()for k,c in net.items()}))
    print('FROZEN',sha(out/'freeze.json'),flush=True)
    extra={}
    seen=set()
    counts=Counter()
    with (out/'answers.jsonl').open('x') as outlog,(out/'steps.jsonl').open('x') as steps, \
         (out/'errors').open('xb')as err,subprocess.Popen([HERE/'step',lab/GEN],stdin=subprocess.PIPE,
          stdout=subprocess.PIPE,stderr=err,text=True,env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')) as cpu:
        def ask(p,seq):
            if known[p][:len(seq)]==seq:
                return known[p][len(seq)]
            key=(p,seq)
            if key not in extra:
                print(len(p),len(seq),*p,*seq,file=cpu.stdin,flush=True)
                w,end,_=map(int,cpu.stdout.readline().split())
                assert (w==7)==bool(end)
                extra[key]=w
                print(json.dumps([p,seq,w],separators=(',',':')),file=steps)
            return extra[key]
        for panel,i,p,doc,addr,agree in entries:
            n=len(doc)
            c=net[n]
            ids=sum((bits(t,16)for t in doc),())
            def at(t):
                return tuple(int(t==x)for x in doc)
            for mode in ('follow','opening','unconfirmed','first'):
                active=(0,)*n
                ptr=bits(1<<addr,n)
                live=done=0
                seq=()
                trace=[]
                while True:
                    g=ask(p,seq)
                    flags=(live,done,int(mode=='opening'),int(mode=='first'),int(agree or mode=='unconfirmed'))
                    obs=at(seq[-1] if seq else None)+at(g)+active+ptr+(1,)*n+flags+bits(g,16)+ids
                    z=c.run(obs)
                    y=number(z[:16])
                    hit,live,done=z[16:19]
                    active=z[19:19+n]
                    ptr=z[19+n:]
                    event=n,hit,live,done,g!=y
                    if event not in seen:
                        assert c.literal(obs)==z
                        seen.add(event)
                    assert (g==7)==(y==7)
                    trace.append([g,y,hit,live,done,number(active),number(ptr)])
                    counts['decisions']+=1
                    if y==7:
                        break
                    seq+=y,
                print(json.dumps([panel,i,mode,trace],separators=(',',':')),file=outlog)
        cpu.stdin.close()
        assert cpu.wait()==0
    save(out/'sealed.json',dict(files={k.name:sha(k)for k in out.iterdir()},counts=counts,
         new=len(extra),literal_controls=len(seen)))
    print('Committed',sha(out/'sealed.json'),counts,'new',len(extra),'literal',len(seen))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    run(*[Path(s).resolve()for s in sys.argv[1:]])
