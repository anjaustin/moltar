"""Device differences and second tally of support using literal clauses.
Keep the two devices paired and separate from all original control scores.
"""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import HERE,sha,get,save

def assert_record(r):
    source=r['docs'][1]
    kind=r['form']
    matches=re.findall(r'\b([A-Z]) (?:leaves )?at (\d\d:\d\d)',source)
    backwards=re.findall(r'At (\d\d:\d\d) bus ([A-Z]) departs',source)
    matches.extend((b,x)for x,b in backwards)
    if 'unknown' in source.lower():
        goal=None
    else:
        assert len(matches) in (2,3)
        if 'reversed.' in source:
            assert len(matches)==2
            (b,x),(c,y)=matches
            matches=[(b,y),(c,x)]
        goal=dict(matches)[r['requested']]
    assert goal==r['goal']
    for value,ok in [('base','before'),('switched','after')]:
        literal=r[value]in [f"{start}{r['requested']} {v} at {goal}."for v in ('leaves','departs')for start in ('','Bus ')]
        assert literal==r[ok],(r['panel'],kind,r['index'],r[value],r[ok],literal)

def run(host,phone):
    vals=[]
    signatures={}
    for p in (host,phone):
        note=get(p/'results.json')
        assert note['samples']==sha(p/'graded.json') and note['capture']==sha(p/'sealed.json')
        signatures[p.name]=sha(p/'results.json')
        rows=get(p/'graded.json')
        for r in rows:assert_record(r)
        vals.append({(r['panel'],r['index']):r for r in rows})
        assert len(vals[-1])==len(rows)
    hostrows,phonerows=vals
    assert len(hostrows)==996 and len(phonerows)==208 and phonerows.keys() < hostrows.keys()
    sorted_counts=defaultdict(Counter)
    for key,a in phonerows.items():
        b=hostrows[key]
        assert (a['docs'],a['requested'],a['goal'])==(b['docs'],b['requested'],b['goal'])
        for k in ['overall',key[0]]:
            x=sorted_counts[k]
            x['cases']+=1
            for item in ('address','scores','base','switched','before','after','ids','changes','hits'):
                x['equal_'+item]+=a[item]==b[item]
            x['same_rank']+=(a['scores'][0]>=a['scores'][1])==(b['scores'][0]>=b['scores'][1])
    ns={k:median(r['times'][k] for r in phonerows.values())for k in a['times']}
    ns['opened_and_gated']=median(r['times']['opening']+r['times']['gate']for r in phonerows.values())
    ns['switch_minus_baseline']=median(r['times']['switched']-r['times']['plain']for r in phonerows.values())
    ns['with_retrieval_and_opening']=median(sum(r['times'][k]for k in ('retrieval','opening','switched'))for r in phonerows.values())
    assert ns['opened_and_gated']==get(phone/'results.json')['median_ns']['reader_and_gate']
    print('Two-device measurements',dict(sorted_counts),'phone medians (ns)',ns)
    save(HERE/'cross-live.json',dict(receipts=signatures,code=sha(__file__),counts=sorted_counts,phone_ns=ns))

if __name__=='__main__':
    assert __debug__
    run(*map(Path,sys.argv[1:]))
