"""Independent checks on the batched first-change arithmetic."""
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import first_divergence as d
from live import original,parts

def by_address(g,doc):
    post=defaultdict(list)
    for k,x in enumerate(doc[:-1]):post[x].append(k+1)
    return dict(d.interventions(g,doc,post))

def single(g,doc,a):
    active=None
    for j in range(1,len(g)):
        z=active if active is not None else [i+1 for i,v in enumerate(doc[:-1]) if v==g[j-1]]
        choices=[i for i in z if doc[i]==g[j]]
        if len(z)<2 or a not in z or not choices:
            if active is not None:break
            continue
        if a not in choices:return j,doc[a]
        if len(choices)==1:break
        a+=1
        active=[i+1 for i in choices if i+1<len(doc)]
    return None

def run():
    base=d.HERE
    counts=Counter()
    for n in range(1,8):
        for doc in product(range(2),repeat=n):
            for raw in product(range(3),repeat=5):
                g=raw+(7,)
                m=by_address(g,doc)
                for a in range(n):
                    assert m.get(a)==single(g,doc,a)
                    counts['finite']+=1
                    counts['finite_changed']+=a in m
    table=d.vocab()
    parents={}
    for name in ['follow','mac-build-01','arm-build-01']:
        p=base/name
        parents[name]=d.sha(p/'results.json')
        m=d.get(p/'results.json')
        assert m['capture']==d.sha(p/'sealed.json')
        assert m.get('graded',m.get('samples'))==d.sha(p/'graded.json')
    f=base/'follow'
    for (k,i,p,doc,a,live),(k1,i1,rr) in zip(d.get(f/'inputs.json'),d.get(f/'graded.json'),strict=True):
        assert (k,i)==(k1,i1)
        hits=rr['follow']['changes']
        actual=by_address(rr['full']['ids'],doc).get(a)if live else None
        assert actual==((hits[0][0],hits[0][2])if hits else None)
        counts['initial']+=1
        counts['initial_changed']+=bool(hits)
    for parent,dev in [('mac-build-01','host'),('arm-build-01','phone')]:
        for (tag,i,x,prev),r in zip(original(dev),d.get(base/parent/'graded.json'),strict=True):
            assert (tag,i)==(r['panel'],r['index'])
            doc=list(parts(table,prev[0],x['docs']))[r['address'][2]]
            a,live=r['address'][-2:]
            actual=by_address(prev[1],doc).get(a)if live else None
            want=next(((j,b)for j,(u,b)in enumerate(zip(prev[1],r['ids']))if u!=b),None)
            assert actual==want
            counts[dev]+=1
            counts[dev+'_changed']+=actual is not None
    print(counts)
    d.save(d.P/'first_controls.json',dict(code=d.sha(__file__),test=d.sha(base/'first_divergence.py'),
                                          parents=parents,counts=counts))

if __name__=='__main__':
    assert __debug__
    run()
