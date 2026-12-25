"""Post-run address comparison; no new generation, optimizer or answer edits.

Challenge the hypothesis that a perfect location requires semantic reasoning:
can just the nearest later numeral to a shared word in the retrieved passage
explain the same choices? This supplied comparison consumes the native
winner and question. It cannot choose words, establish authority or decide
when to intervene. Break ties by earliest byte and keep missing proposals.
"""
from pathlib import Path
import sys
from collections import Counter,defaultdict
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import HERE,sha,get,save
from switch import signals,read

def nearest(q,text):
    units=list(re.finditer(r'\w+|[^\w\s]',text.lower()))
    keys=set(re.findall(r'\w+|[^\w\s]',q.lower()))
    pairs=[(i-j,w.start())for i,w in enumerate(units)if w[0].isdigit()
           for j in range(i)if units[j][0]in keys]
    if pairs:return min(pairs)[1]
    return None

def initial():
    readings=signals()
    counts=defaultdict(Counter)
    for group,cases in [('time',get(HERE/'run/cases.json')),('contrast',[(x['question'],x['docs'])for x in read()[0]])]:
        path=HERE/'opening'/f'cells-{group}.txt'
        for i,((q,ds),obs)in enumerate(zip(cases,path.read_text().splitlines(),strict=True)):
            if len(ds)!=2:continue
            _,chosen,j=map(int,obs.split())
            at=list(re.finditer(r'\w+|[^\w\s]',ds[chosen].lower()))[j].start()
            winner=max(range(2),key=lambda k:readings[q,ds[k]]['native'])
            proximity=nearest(q,ds[winner])
            k=('order'if i<400 else 'repetition')if group=='time'else ('time'if ' time 'in q else 'route')
            r=counts[k]
            r['cases']+=1
            r['same_exact_address']+=winner==chosen and proximity==at
            r['no_proposal']+=proximity is None
    return counts

def more(path):
    records=get(path/'graded.json')
    assert sha(path/'graded.json')==get(path/'results.json')['samples']
    counts=defaultdict(Counter)
    for x in records:
        d=x['scores'].index(max(x['scores']))
        doc=x['docs'][d]
        a=nearest("What time does bus "+x['requested']+" leave?",doc)
        k=x['panel']+'/'+x['form']
        r=counts[k]
        r['cases']+=1
        r['same_exact_address']+=d==x['address'][2] and a==x['address'][3]
        r['no_proposal']+=a is None
        r['location_matches_target']+=a is not None and doc[a:a+5]==x['goal']
    return counts

if __name__=='__main__':
    assert __debug__
    where=Path(sys.argv[1])
    counts=initial() if where.name=='opening'else more(where)
    print(dict(counts))
    save(where/'proximity.json',dict(code=sha(__file__),parent=sha(where/'results.json'),counts=counts))
