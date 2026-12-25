"""Exact maximum normalized matches with one fixed source address per story.

RAW. Post-run ceiling only. Keep all 500 original CoQA first turns. The
oracle may use the reference to choose an address, or disable switching
entirely. The end event stays with LFM2. Use only the original follow rule.

NODES. For each of the baseline misses, enumerate first differences at
every story position. No different first ID means no different reply.
Before activating LFM2, reject a first-edit prefix only with a proof that
no continuation can meet the normalized target. All complete whitespace-
terminated words are final. Additionally, for an ASCII prefix ending with
a nonempty alphanumeric fragment after punctuation deletion, a continuation
can only extend its word or leave it intact. That fragment must therefore
be a prefix of the next requested word, or of a removable article.
Preserve other fragments. Any prefix with invalid UTF-8 inside the last
partial character is kept if closed words do not rule it out.

REFLECT. Check first-edit existence independently at EVERY address with
sequential source comparisons. Use a fresh frozen LFM2 process for each
pass over all surviving candidates, reusing only identical prefixes of
the same prompt. Every generated response runs until EOG. Independently
replay the complete trace for each candidate with the compiled circuit.
The reference never enters either forecast, the circuit or the prompt.

SYNTHESIZE. Answer only the existence question under one normalized
reference. This ceiling does not measure semantic correctness. Do not
score the hypothetical prefixes as natural generations.
"""
import os
from collections import defaultdict,Counter
import string
import json
import sys
import subprocess as sp
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from first_qa import HERE,B,get,save,sha,read,LAB,GEN,verify,Network,w,vocab
from first_divergence import closed_prefix,normalize
from first_controls import by_address

D=HERE/'coqa-first-01'
OUT=HERE/'coqa-bound-01'

def alt(g,doc,start,post):
    # Single-position evaluation for comparison to the batched enumeration.
    active=None
    for j in range(1,len(g)):
        pool=post.get(g[j-1],()) if active is None else active
        same=[i for i in pool if doc[i]==g[j]]
        if start not in pool or len(pool)<2 or not same:
            if active is not None:break
            continue
        if doc[start]!=g[j]:return j,doc[start]
        if len(same)<2:break
        start+=1
        active=[i+1 for i in same if i+1<len(doc)]

def reject(ids,table,target):
    # Whitespace makes earlier words independent of every suffix.
    raw=b''.join(table[i][1]for i in ids)
    closed=closed_prefix(ids,table)
    if closed!=target[:len(closed)]:return 'closed_words'
    if not raw.isascii():return
    plain=raw.decode('ascii').lower().translate(str.maketrans('','',string.punctuation))
    part=plain[max((i+1 for i,v in enumerate(plain)if v.isspace()),default=0):]
    options=['a','an','the']+target[len(closed):len(closed)+1]
    if part.isalnum() and not any(q.startswith(part) for q in options):return 'partial_word'

def data():
    receipt=get(D/'results.json')
    assert receipt['capture']==sha(D/'sealed.json') and receipt['samples']==sha(D/'graded.json')
    assert all(sha(D/k)==s for k,s in get(D/'sealed.json')['files'].items())
    assert all(sha(k)==s for k,s in get(D/'freeze.json')['sources'].items())
    assert sha(LAB/GEN)==get(D/'freeze.json')['generator']
    assert all(sha(LAB/'native-build/bin'/k)==s for k,s in verify(HERE/'run')['libs'].items())
    return zip(read(D/'input'),get(D/'graded.json'),w.A.build.dataset(B,'validation'),read(D/'raw'),strict=True)

def plans():
    t=vocab()
    totals=Counter()
    todo={}
    solved=[]
    for j,((_,s,e,p),m,x,(idx,_,_))in enumerate(data()):
        assert idx==j
        doc=p[s:e]
        g=m['full']['ids']
        target=normalize(x['answers']['input_text'][0]).split()
        batched=by_address(g,doc)
        post=defaultdict(list)
        for i,k in enumerate(doc[:-1]):post[k].append(i+1)
        totals['questions']+=1
        if m['full']['exact']:solved.append(j)
        for i in range(len(doc)):
            totals['positions']+=1
            z=alt(g,doc,i,post)
            assert z==batched.get(i)
            if m['full']['exact']:
                totals['already_solved_positions']+=1
                continue
            if z is None:
                totals['unchanged']+=1
                continue
            k,y=z
            reason=reject(g[:k]+[y],t,target)
            if reason:
                totals[reason]+=1
                continue
            totals['remaining']+=1
            todo.setdefault(str(j),[]).append([i,k,y])
        for v in m.values():
            if v['exact']:
                assert all(not reject(v['ids'][:l],t,target)for l in range(1,len(v['ids'])))
    assert sum(totals[z]for z in ('already_solved_positions','unchanged','closed_words','partial_word','remaining'))==totals['positions']
    assert totals['positions']==get(D/'divergence.json')['totals']['possible_addresses']
    return dict(code={str(f):sha(f)for f in (Path(__file__),HERE/'first_divergence.py',HERE/'first_controls.py',
          D/'divergence.json',D/'results.json',D/'sealed.json',D/'freeze.json',HERE/'reference-01/first_controls.json')},
          counts=totals,solved=solved,candidates=todo)

def collect():
    plan=plans()
    OUT.mkdir()
    save(OUT/'freeze.json',plan)
    extra=[]
    counts=Counter()
    env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')
    with (OUT/'traces').open('x')as f,(OUT/'log').open('xb') as err,sp.Popen([HERE/'step',LAB/GEN],
         stdin=sp.PIPE,stdout=sp.PIPE,stderr=err,text=True,env=env)as cpu:
        for j,((_,s,e,p),m,x,(idx,_,raw))in enumerate(data()):
            if str(j)not in plan['candidates']:continue
            assert idx==j
            doc=p[s:e]
            known={}
            for x in raw.values():
                path=()
                for g,y,*_ in x:
                    assert known.setdefault(path,g)==g
                    path+=y,
            for start,first,replacement in plan['candidates'][str(j)]:
                trace=[]
                seq=()
                active=None
                addr=start
                closed=False
                while True:
                    if seq not in known:
                        print(len(p),len(seq),*p,*seq,file=cpu.stdin,flush=True)
                        g,end,_=map(int,cpu.stdout.readline().split())
                        assert bool(end)==(g==7)
                        extra.append((j,seq,g))
                        known[seq]=g
                    g=known[seq]
                    a=active if active is not None else [i for i in range(1,len(doc))if seq and doc[i-1]==seq[-1]]
                    hit=not closed and addr in a and len(a)>1 and any(doc[z]==g for z in a)
                    y=doc[addr] if hit else g
                    if hit:addr+=1
                    matches=[z for z in a if doc[z]==y]
                    more=hit and len(matches)>1
                    closed=closed or ((active is not None or hit)and not more)
                    active=[z+1 for z in matches if z+1<len(doc)]if more else None
                    assert (y==7)==(g==7)
                    trace.append([g,y,int(hit),int(more),int(closed)])
                    if y==7:break
                    seq+=y,
                assert next((i,y)for i,(g,y,*_)in enumerate(trace)if y!=g)==(first,replacement)
                print(json.dumps([j,start,trace],separators=(',',':')),file=f)
                counts['observed']+=len(trace)
                counts['natural']+=1
        cpu.stdin.close()
        assert cpu.wait()==0
    assert counts['natural']==plan['counts']['remaining']
    extra.sort(key=lambda v:(-v[0],v[1]))
    save(OUT/'extra.json',extra)
    prompts=[z[-1]for z in read(D/'input')]
    requests=''.join(' '.join(map(str,(len(prompts[j]),len(seq),*prompts[j],*seq)))+'\n'for j,seq,g in extra)
    with (OUT/'replay').open('xb')as f,(OUT/'replay.log').open('xb')as err:
        sp.run([HERE/'step',LAB/GEN],input=requests.encode(),stdout=f,stderr=err,env=env,check=True)
    for row,(_,_,v)in zip((OUT/'replay').read_text().splitlines(),extra,strict=True):
        g,end,_=map(int,row.split())
        assert v==g and bool(end)==(g==7)
        counts['recomputed']+=1
    assert plan==plans()
    save(OUT/'sealed.json',dict(counts=counts,files={x.name:sha(x)for x in OUT.iterdir()}))
    print('Sealed',sha(OUT/'sealed.json'),dict(counts))

def grade():
    assert all(sha(OUT/k)==h for k,h in get(OUT/'sealed.json')['files'].items())
    plan=get(OUT/'freeze.json')
    assert plan==plans()
    n=get(D/'freeze.json')['width']
    net=Network(D,n)
    t=vocab()
    extra={(j,tuple(seq)):g for j,seq,g in get(OUT/'extra.json')}
    used=set()
    raw=iter(read(OUT/'traces'))
    match=[]
    for j,((_,s,e,p),m,x,(_,_,traces))in enumerate(data()):
        if str(j)not in plan['candidates']:continue
        doc=p[s:e]
        known={}
        for seq in traces.values():
            prefix=()
            for g,y,*_ in seq:
                assert known.setdefault(prefix,g)==g
                prefix+=y,
        def bank(token):return bytes((token>>k)&1 for k in range(16))
        tokens=b''.join(map(bank,doc))+bytes((n-len(doc))*16)
        mask=bytes([1])*len(doc)+bytes(n-len(doc))
        postings={wrd:bytes(int(wrd==v)for v in doc)+bytes(n-len(doc))for wrd in set(doc)}
        for start,_,_ in plan['candidates'][str(j)]:
            index,pos,seq=next(raw)
            assert (j,start)==(index,pos)
            active=bytes(n)
            pointer=bytes([int(i==start)for i in range(n)])
            status=bytes(2)
            path=()
            for g,y,h,l,d in seq:
                if path in known:assert g==known[path]
                else:
                    assert extra[j,path]==g
                    used.add((j,path))
                prev=postings.get(path[-1]if path else None,bytes(n))[:len(doc)-1]+bytes(n+1-len(doc))
                pins=prev+postings.get(g,bytes(n))+active+pointer+mask+status+b'\0\0\1'+bank(g)+tokens
                result=net.run(pins)
                assert result[:19]==bank(y)+bytes([h,l,d])
                status=result[17:19]
                active=result[19:n+19]
                pointer=result[n+19:]
                path+=y,
            assert path[-1]==7 and [i for i in path if t[i][0]]==[7]
            try:text=b''.join(t[i][1]for i in path[:-1]).decode()
            except UnicodeDecodeError:continue
            ref=x['answers']['input_text'][0]
            if normalize(text)==normalize(ref):match.append([j,start,text,ref])
    assert used==extra.keys() and next(raw,None)is None
    result=dict(source=sha(__file__),capture=sha(OUT/'sealed.json'),counts=plan['counts'],trials=len(plan['candidates']),
                solved_before=len(plan['solved']),new=match,ceiling=len(plan['solved'])+len({v[0]for v in match}))
    save(OUT/'results.json',result)
    print(result)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='run':collect()
    elif sys.argv[1]=='score':grade()
