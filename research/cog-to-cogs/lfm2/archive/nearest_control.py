"""Post-hoc host control: replace only the opening with locality.nearest.

Pick the closest numeral after any question word in the native winning
passage, earliest byte on ties. If there is no numeral, disable the read.
No subject detector or references. Drive the existing switch to EOG using
the exact historical greedy ID at every recorded prefix, or the same frozen
CPU if a new prefix is needed. Mark unseen irregular answers separately.
This is an intentionally numeric control, not a model for general prose.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import os
import subprocess as sp
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import HERE,LAB,GEN,sha,get,save,vocab,lines,validate,original,parts,wiring
from follow import bits,number
from locality import nearest
from check import design

HOST=HERE/'mac-build-01'

def run(out):
    meta=validate(HOST)
    assert all(sha(HOST/k)==v for k,v in get(HOST/'sealed.json').items())
    out.mkdir()
    table=vocab()
    save(out/'inputs.json',dict(sources={str(p):sha(p)for p in (
        Path(__file__),HERE/'locality.py',HERE/'follow.py',HERE/'step',HOST/'sealed.json')},
        model=meta['staged'][GEN]))
    networks={}
    counts=Counter()
    with (out/'traces').open('x')as f,(out/'log').open('xb') as err,sp.Popen([HERE/'step',LAB/GEN],
        stdin=sp.PIPE,stdout=sp.PIPE,stderr=err,text=True,env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')) as cpu:
        for (panel,i,x,_),tr in zip(original('host'),lines(HOST/'raw'),strict=True):
            p=tr[6]
            q,docs=x['question'],x['docs']
            chosen=tr[4].index(max(tr[4]))
            span=nearest(q,docs[chosen])
            doc=list(parts(table,p,docs))[chosen]
            loc=0 if span is None else [k for k,w in enumerate(doc)for _ in table[w][1]][span]
            key=(chosen,span)
            observed={}
            for control in tr[-2:]:
                path=()
                for g,y,*_ in control[-1]:
                    assert observed.setdefault(path,g)==g
                    path+=y,
            if list(key)==tr[5][2:4] and tr[5][-1]:
                counts['identical_inputs']+=1
                trace=sorted(tr[-2:])[1][-1]
            else:
                counts['fresh_circuit']+=1
                path=()
                n=len(doc)
                if n not in networks:networks[n]=wiring(n)
                c=networks[n]
                active=(0,)*n
                pointer=bits(1<<loc,n)
                live=done=0
                bank=sum((bits(t,16) for t in doc),())
                trace=[]
                while True:
                    if path in observed:g=observed[path]
                    else:
                        print(len(p),len(path),*p,*path,file=cpu.stdin,flush=True)
                        g,end,_=map(int,cpu.stdout.readline().split())
                        assert (g==7)==bool(end)
                        counts['new_cpu_states']+=1
                    at=lambda value:tuple(int(t==value)for t in doc)
                    pins=at(path[-1]if path else None)+at(g)+active+pointer+(1,)*n
                    a=c.run(pins+(live,done,0,0,int(span is not None))+bits(g,16)+bank)
                    y=number(a[:16])
                    hit,live,done=a[16:19]
                    active=a[19:n+19]
                    pointer=a[19+n:]
                    trace.append([g,y,hit,live,done])
                    assert (y==7)==(g==7)
                    if y==7:break
                    path+=y,
            print(json.dumps([panel,i,key,trace],separators=(',',':')),file=f)
        cpu.stdin.close()
        assert cpu.wait()==0
    save(out/'sealed.json',dict(files={k.name:sha(k)for k in out.iterdir()},counts=counts))
    print('Control capture',counts)

def check(out):
    assert all(sha(out/k)==v for k,v in get(out/'sealed.json')['files'].items())
    assert all(sha(p)==v for p,v in get(out/'inputs.json')['sources'].items())
    assert sha(HOST/'graded.json')==get(HOST/'results.json')['samples']
    t=vocab()
    stats=defaultdict(Counter)
    groups=defaultdict(list)
    for r,(panel,i,key,trace)in zip(get(HOST/'graded.json'),lines(out/'traces'),strict=True):
        assert (panel,i)==(r['panel'],r['index'])
        seq=[y for g,y,*_ in trace]
        assert seq[-1]==7 and [j for j in seq if t[j][0]]==[7]
        text=b''.join(t[j][1]for j in seq[:-1]).decode()
        if text==r['base']:good=r['before']
        elif text==r['switched']:good=r['after']
        else:
            v=design.time_field(text,r['requested'])
            assert v is not None and panel!='fresh',(r,text)
            good=v==r['goal']
        for tag in ('all',panel+'/'+r['form']):
            c=stats[tag]
            c['questions']+=1
            c['same_address']+=key==r['address'][2:4]
            c['same_ids']+=seq==r['ids']
            c['correct_nearest']+=good
            c['correct_learned']+=r['after']
            c['gain_learned']+=r['after'] and not good
            c['loss_learned']+=not r['after'] and good
            groups[tag,panel,r['group']].append((good,r['after']))
    for (tag,_,_),group in groups.items():
        stats[tag]['n_groups']+=1
        stats[tag]['nearest_complete']+=all(x for x,y in group)
        stats[tag]['learned_complete']+=all(y for x,y in group)
    print('All',stats['all'],'time first',stats['23/clock'])
    save(out/'results.json',dict(code=sha(__file__),capture=sha(out/'sealed.json'),
         host=sha(HOST/'results.json'),stats=stats))

if __name__=='__main__':
    assert __debug__
    d=HERE/'nearest-01'
    if sys.argv[1]=='run':run(d)
    if sys.argv[1]=='score':check(d)
