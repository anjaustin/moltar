"""Independent vote sums for the all-line opening diagnostic on the fixed panels."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import HERE,B,SRC,D,get,save,sha
sys.path.insert(0,str(D))
import attention as A

def checkpoint(p):
    with p.open('rb') as f:
        size=lambda:A.block(f,'<I')[0]
        words=['']+[''.join(chr(x-1)for x in A.vector(f)) for _ in range(size()-1)]
        for _ in range(size()):A.vector(f)
        for _ in range(size()):
            A.vector(f)
            A.block(f,'<II')
        for _ in range(A.block(f,'<Q')[0]):A.block(f,'<II')
        banks=[]
        for _ in range(5):
            w={}
            for j in range(A.block(f,'<Q')[0]):
                v,n=A.block(f,'<Qq')
                key=v>>56,(v>>28)%2**28,v%2**28
                w[key]=n
            banks.append(w)
        assert not f.read(1)
    return {word:i for i,word in enumerate(words)},banks[2]

def shape(x):
    v=0
    for ch in x:
        v|=1 if '0'<=ch<='9' else 2 if 'a'<=ch<='z' or ord(ch)>127 else 4
    return v

def profile(mem,q,line,j,words,weights):
    width=int.bit_length
    ids=lambda w:words.get(w,len(words))
    a,b=map(ids,q[:2])
    left=A.gap(next((k for k in reversed(range(j))if line[k]in q),A.ABSENT),j)
    right=A.gap(next((k for k in range(j+1,len(line))if line[k]in q),A.ABSENT),j)
    loc,tail,near=width(j),width(len(line)-1-j),left+128*right
    last,word,nxt=(['']+line+[''])[j:j+3]
    u,w,v=map(ids,(last,word,nxt))
    kind=shape(word)
    pat=shape(last)+8*kind+64*shape(nxt)
    flags=int(word in q)+2*(last in q)+4*(nxt in q)
    r=mem.w[word]
    f=[w,u,v,kind,pat,flags,loc,tail,left,right,near,(a,w),(a,u),(a,v),(a,kind),
       (a,flags),(a,loc),(a,tail),(a,left),(a,right),(a,pat),(b,kind),(b,flags),(b,u),
       (b,w),(kind,flags),(near,flags),r,(a,r),(flags,loc),width(len(word)),flags&1,
       (a,flags&1),(b,v)]
    assert len(f)==34
    return {k:weights.get((k,*(value if isinstance(value,tuple)else(value,0))),0)
            for k,value in enumerate(f,1)}

def audit():
    d=HERE/'opening'
    p=B/'direct-02/train/full.model'
    assert sha(p)==get(d/'inputs.json')['checkpoint']
    words,weights=checkpoint(p)
    questions=get(HERE/'run/cases.json')
    relations=[r for r in map(json.loads,(SRC/'relations/turns.jsonl').read_bytes().splitlines())
               if r['kind']=='ordinary' and r['task'].startswith(('time_','route_'))]
    interventions=dict(intact=set(),drop_second={22,23,24,25,34},drop_shape={4,5,15,21,22,26},
                       drop_distance={9,10,11,19,20,27},drop_flags={6,16,23,26,27,30,32,33},
                       drop_location={7,8,17,18,30},
                       drop_lexical={1,2,3,12,13,14,24,25,34},
                       blank=set(range(1,35)))
    interventions.update({f'drop_{k}':{k} for k in range(1,35)})
    counts=defaultdict(lambda:defaultdict(Counter))
    observations=0
    for case,rows in [('time',questions),('contrast',[(r['question'],r['docs'])for r in relations])]:
        for i,((query,docs),record) in enumerate(zip(rows,(d/f'cells-{case}.txt').read_text().splitlines(),strict=True)):
            _,s,z=map(int,record.split())
            mem=A.Evidence('\n'.join(docs))
            q=A.build.tokens(query)
            opts={(t,j):profile(mem,q,line,j,words,weights)for t,line in enumerate(mem.lines)for j in range(len(line))}
            totals={k:sum(v.values())for k,v in opts.items()}
            assert (s,z)==max(totals,key=totals.get)
            observations+=1
            if len(docs)!=2:continue
            group=('order'if i<400 else 'repetition')if case=='time'else relations[i]['task'][:-2]
            bus=query.split('bus ')[1][0]
            if group=='route':
                doc,=filter(lambda d:'goes'in d,docs)
                dest=dict(re.findall('([KM]) goes to (Knoll|Moss)',doc))[bus].lower()
                target=docs.index(doc),A.build.tokens(doc).index(dest)
            else:
                doc,=filter(lambda d:'leaves'in d,docs)
                # Build the target independently from character spans in the
                # printed timetable. No target enters the learned vote sums.
                start=re.search(r'\b'+bus+r' (?:leaves )?at (\d\d:\d\d)',doc).start(1)
                target=docs.index(doc),len(A.build.tokens(doc[:start]))
            for arm,remove in interventions.items():
                values={k:totals[k]-sum(v[f]for f in remove)for k,v in opts.items()}
                winner=max(values,key=values.get)
                report=counts[group][arm]
                report['n']+=1
                report['record']+=winner[0]==target[0]
                report['position']+=winner==target
                report['change']+=winner!=(s,z)
                report['tied']+=sum(v==values[winner]for v in values.values())>1
    assert observations==2068
    save(d/'votes.json',dict(checkpoint=sha(p),records=sha(d/'records.json'),count=observations,
         code=sha(__file__),counts=counts))
    for name,table in counts.items():
        print(name,{k:v['position'] for k,v in table.items()if not k.split('_')[-1].isdigit() or v['position']!=table['intact']['position']})

if __name__=='__main__':
    assert __debug__
    audit()
