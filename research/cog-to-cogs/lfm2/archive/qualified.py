"""What survives at the learned address if the source changes its authority?

The earlier label protocol has matching triples: confirmed K/M, reversed K/M,
and unresolved K/M. Preserve the same subject, source order and printed times.
The reduced observation is deliberately narrower than the full circuit:
retain only the requested subject, the route, the printed timetable sentence,
the learned document and offset, and the ColBERT agreement bit. Also measure
what changes if both full responses are visible, or if the qualifier is kept.
Bound how many of the three distinct required commitments an arbitrary
deterministic function of each observation could satisfy on this fixed panel.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import sha,save,get

def audit(where):
    x=get(where/'results.json')
    assert x['samples']==sha(where/'graded.json')
    subjects=defaultdict(dict)
    for r in get(where/'graded.json'):
        label=r['form']
        if r['panel']=='24' and label in ('correct','reversed','unknown'):
            a,b=r['docs']
            key=(r['requested'],a,b.partition('.')[0])
            assert label not in subjects[key]
            subjects[key][label]=r
    cells=defaultdict(lambda:defaultdict(Counter))
    totals=Counter()
    for key,v in subjects.items():
        assert set(v)=={'correct','reversed','unknown'} and len({y['goal'] for y in v.values()})==3
        a,b,c=[v[k]for k in ('correct','reversed','unknown')]
        totals['matched_triples']+=1
        for field in ['address','base','switched','hits','changes','scores','selected']:
            totals['same_'+field]+=a[field]==b[field]==c[field]
            totals['same_two_'+field]+=a[field]==b[field]
        for label,y in v.items():
            pos=tuple(y['address'])
            for k,obs in dict(reduced=(pos,),both_answers=(pos,y['base'],y['switched']),
                              qualified=(pos,y['docs'][1])).items():
                cells[k][key,obs][y['goal']]+=1
            totals['ordinary_'+label]+=y['before']
            totals['switched_'+label]+=y['after']
    stats={}
    for k,c in cells.items():
        n=sum(sum(v.values())for v in c.values())
        best=sum(max(v.values())for v in c.values())
        safe=sum(sum(v.values()) for v in c.values()if len(v)==1)
        stats[k]=dict(turns=n,distinct=len(c),incompatible=sum(len(v)>1 for v in c.values()),
                      at_most_correct=best,minimum_failures=n-best,at_most_unambiguous=safe)
    save(where/'qualified.json',dict(parent=sha(where/'results.json'),code=sha(__file__),cases=totals,limits=stats))
    print(where.name,totals,stats)

if __name__=='__main__':
    assert __debug__
    for arg in sys.argv[1:]:
        audit(Path(arg))
