"""Separate host diagnostic: ceiling of one fixed position, with hindsight.

RAW: the 996 sealed host prompts, including all errors in both arms.
For the 911 questions with a successful recorded path we have a witness
already. For every other question try every position of the native winning
document. Nothing in this run is used as training or to pick a new rule.
The denominator stays 996. This is an existence test, not a model score.

NODES: choose a single position before any text is emitted, or do nothing.
The document stays immutable. Reuse the exact frozen follow.py circuit,
with the native winning document and each possible 1-hot address. The
prefix and the original model define the greedy ID. Preserve all full
contexts, every emitted ID and the model's own stop. Exact prefix caching
within one prompt only. Check all new states against a fresh CPU instance.

REFLECT: verify the entire path for each address with the independent
occurrence arithmetic. Check that the actual learned address or disabled
path replays exactly. Seal unequal whole texts, including awkward or
ungrammatical continuations, for the earlier support rubric before
calculating the upper bound. No change to old grades, instances or runs.

SYNTHESIZE: how much more could altering a pointer accomplish than
permitting/refusing the old pointer? Include the unresolvable cases;
actual success would require a way to learn which action to take.
"""
from collections import Counter
from pathlib import Path
import json
import sys
import os
import subprocess as sp
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import HERE,LAB,GEN,sha,get,save,vocab,lines,validate,original,parts,wiring,verify
from follow import bits,number
from check import design

HOST=HERE/'mac-build-01'
OUT=HERE/'address-01'

def cases():
    report=get(HOST/'results.json')
    assert report['samples']==sha(HOST/'graded.json') and report['capture']==sha(HOST/'sealed.json')
    assert all(sha(HOST/k)==v for k,v in get(HOST/'sealed.json').items())
    table=vocab()
    archive=zip(original('host'),get(HOST/'graded.json'),lines(HOST/'raw'),strict=True)
    for (label,i,x,old),row,t in archive:
        assert (label,i)==(row['panel'],row['index']) and t[6]==old[0] and t[4]==row['scores']
        if row['before'] or row['after']:continue
        sel=t[4].index(max(t[4]))
        doc=list(parts(table,t[6],x['docs']))[sel]
        assert 7 not in doc
        known={}
        for path in t[-2:]:
            ids=()
            for g,y,*_ in path[-1]:
                assert known.setdefault(ids,g)==g
                ids+=y,
        yield t[0],t[6],doc,known,x,row,old[1]

def inputs():
    assert validate(HOST)['device']=='host'
    base=verify(HERE/'run')
    assert sha(LAB/GEN)==base['models'][GEN]
    assert all(sha(LAB/'native-build/bin'/n)==h for n,h in base['libs'].items())
    assert get(HERE/'follow/freeze.json')['step']==sha(HERE/'step')
    pins=[Path(__file__),HERE/'step',HERE/'live.py',HERE/'follow.py',HOST/'results.json',HOST/'authority.json',
          HOST/'sealed.json',HERE/'run/freeze.json',HERE/'reference-01/first_controls.json',
          HERE.parent.parent.parent/'research/cog-to-cogs/relations/PROTOCOL.md',
          HERE.parent.parent.parent/'research/cog-to-cogs/challenge/PROTOCOL.md']
    return dict(sources={str(p):sha(p) for p in pins},ids=[j for j,*_ in cases()])

def collect():
    metadata=inputs()
    assert len(metadata['ids'])==85
    OUT.mkdir()
    save(OUT/'freeze.json',metadata)
    nets={}
    extra=[]
    c=Counter()
    env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')
    with (OUT/'traces').open('x')as f,(OUT/'log').open('xb')as err,sp.Popen([HERE/'step',LAB/GEN],
        stdin=sp.PIPE,stdout=sp.PIPE,stderr=err,text=True,env=env) as cpu:
        for j,p,doc,known,*_ in cases():
            n=len(doc)
            if n not in nets:nets[n]=wiring(n)
            net=nets[n]
            bank=sum((bits(tok,16)for tok in doc),())
            def at(t):return tuple(int(u==t)for u in doc)
            for start in range(n):
                ids=()
                active=(0,)*n
                pointer=bits(1<<start,n)
                trace=[]
                live=done=0
                while True:
                    if ids not in known:
                        print(len(p),len(ids),*p,*ids,file=cpu.stdin,flush=True)
                        g,end,_=map(int,cpu.stdout.readline().split())
                        assert bool(end)==(g==7)
                        extra.append((j,p,ids,g))
                        known[ids]=g
                    g=known[ids]
                    pins=at(ids[-1]if ids else None)+at(g)+active+pointer+(1,)*n
                    state=net.run(pins+(live,done,0,0,1)+bits(g,16)+bank)
                    y=number(state[:16])
                    hit,live,done=state[16:19]
                    active=state[19:19+n]
                    pointer=state[19+n:]
                    assert (g==7)==(y==7)
                    trace.append([g,y,hit,live,done])
                    if y==7:break
                    ids+=y,
                print(json.dumps([j,start,trace],separators=(',',':')),file=f)
                c['natural']+=1
                c['decisions']+=len(trace)
        cpu.stdin.close()
        assert cpu.wait()==0
    extra.sort(key=lambda v:(-v[0],v[2]))
    save(OUT/'extra.json',extra)
    replay=''.join(' '.join(map(str,(len(p),len(ids),*p,*ids)))+'\n'for _,p,ids,_ in extra)
    with (OUT/'replay').open('xb') as f,(OUT/'replay.log').open('xb') as err:
        sp.run([HERE/'step',LAB/GEN],input=replay.encode(),env=env,check=True,stdout=f,stderr=err)
    for line,(_,_,_,v)in zip((OUT/'replay').read_text().splitlines(),extra,strict=True):
        g,end,_=map(int,line.split())
        assert v==g and bool(end)==(v==7)
        c['recomputed']+=1
    assert metadata==inputs()
    save(OUT/'sealed.json',dict(files={f.name:sha(f) for f in OUT.iterdir()},counts=c))
    print(sha(OUT/'sealed.json'),c)

def review():
    assert all(sha(OUT/k)==h for k,h in get(OUT/'sealed.json')['files'].items())
    assert get(OUT/'freeze.json')==inputs()
    table=vocab()
    new={(j,tuple(ids)):(p,g)for j,p,ids,g in get(OUT/'extra.json')}
    used=set()
    forms={}
    raw=iter(lines(OUT/'traces'))
    answers={}
    for j,p,doc,known,x,r,base in cases():
        variants={}
        for i in range(len(doc)):
            a,b,trace=next(raw)
            assert (a,b)==(j,i)
            active=None
            closed=False
            addr=i
            ids=()
            for g,y,h,l,d in trace:
                if ids in known:assert known[ids]==g
                else:
                    assert new[j,ids]==(p,g)
                    used.add((j,ids))
                pool=active if active is not None else [z+1 for z,w in enumerate(doc[:-1])if ids and ids[-1]==w]
                eligible=not closed and addr in pool and len(pool)>1 and any(doc[z]==g for z in pool)
                assert h==eligible and y==(doc[addr]if eligible else g)
                keep=[z for z in pool if doc[z]==y]
                more=eligible and len(keep)>1
                closed=closed or ((eligible or active is not None)and not more)
                assert (l,d)==(more,closed)
                active=[z+1 for z in keep if z+1<len(doc)]if more else None
                addr+=int(eligible)
                ids+=y,
            assert ids[-1]==7 and [z for z in ids if table[z][0]]==[7]
            if r['address'][-1] and i==r['address'][-2]:assert list(ids)==r['ids']
            if not r['address'][-1]:assert base==r['ids']
            ans=b''.join(table[z][1]for z in ids[:-1]).decode()
            grade=False
            if ans not in (r['base'],r['switched']):
                value=design.time_field(ans,r['requested'])
                if value is not None:grade=value==r['goal']
                else:
                    item=dict(question=x['question'],passages=x['docs'],answer=ans,mark=None)
                    grade=design.digest(item)
                    forms[grade]=item
            variants[i]=(ans,grade)
        answers[j]=variants
    assert used==new.keys() and next(raw,None)is None and len(answers)==85
    return answers,forms

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='run':collect()
    elif sys.argv[1]=='review':
        _,sheet=review()
        save(OUT/'review.json',sheet)
        print('Whole replies for review',sha(OUT/'review.json'),len(sheet))
