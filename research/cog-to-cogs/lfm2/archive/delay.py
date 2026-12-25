"""Trace the live interventions and identify the first decision they changed.

Reconstruct a disconnect after the first hit, using only measured paths.
If the first hit emitted the greedy token, the disconnect follows baseline.
If it emitted another token, use the switched run only after verifying it
made no later change. Otherwise we cannot infer a new path and stop.
"""
from pathlib import Path
import sys
import re
from collections import defaultdict,Counter
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent))
import live as c

def audit(folder):
    seal=c.get(folder/'sealed.json')
    assert all(c.sha(folder/k)==v for k,v in seal.items())
    results=c.get(folder/'results.json')
    assert results['samples']==c.sha(folder/'graded.json') and results['capture']==c.sha(folder/'sealed.json')
    rows=c.get(folder/'graded.json')
    v=c.vocab()
    raw=c.lines(folder/'raw')if len(rows)==996 else [z for k in range(0,208,16)for z in c.lines(folder/f'{k}.jsonl')]
    by=defaultdict(Counter)
    complete=defaultdict(list)
    times=defaultdict(list)
    changes=Counter()
    for i,(r,trace) in enumerate(zip(rows,raw,strict=True)):
        assert trace[0]==i and trace[4]==r['scores'] and trace[5]==r['address']
        off,on=sorted(trace[-2:])
        assert on[0]==1 and off[0]==0
        ids=[x[1]for x in on[3]]
        orig=[x[1]for x in off[3]]
        assert orig[-1]==ids[-1]==7 and r['ids']==ids
        diff=[t for t,(g,y,h,*_)in enumerate(on[3])if g!=y]
        hits=[t for t,(g,y,h,*_)in enumerate(on[3])if h]
        assert diff==[k for k,g,y in r['changes']] and hits==r['hits']
        assert len(diff)<=1
        delayed=bool(diff and diff[0]>hits[0])
        opening=bool(diff and not delayed)
        assert (ids!=orig)==bool(diff)
        if diff:
            a=diff[0]
            assert orig[:a]==ids[:a] and orig[a]==on[3][a][0] and ids[a]!=orig[a]
            changes['matching_all_other_tokens']+=orig[a+1:]==ids[a+1:]
            changes['matching_lengths']+=len(orig)==len(ids)
            changes['changed_replies']+=1
            changes['steps_after_first_hit_'+str(a-hits[0])]+=1
        t=r['times']
        for k in ['all','plain_first' if i%2==0 else 'switch_first']:
            times[k].append((t['switched']-t['plain'], t['switched']+t['opening']-t['plain'],
                             t['gate']+t['opening'],t['switched']+t['opening']+t['retrieval']))
        normal=r['before']
        final=r['after']
        first=final if opening else normal
        categories=['all',r['panel']+'/'+r['form']]
        if r['panel']=='27' and r['form']=='three':
            terms=re.findall(r'\b([A-Z]) (?:leaves )?at \d\d:\d\d',r['docs'][1])
            assert len(terms)==3
            categories+=['three/position_'+str(1+terms.index(r['requested']))]
        for key in categories:
            a=by[key]
            a['n']+=1
            a['base']+=normal
            a['only_opening']+=first
            a['follow']+=final
            a['gain_first']+=first and not normal
            a['loss_first']+=normal and not first
            a['changed_first']+=opening
            a['gain_later']+=final and not first
            a['loss_later']+=first and not final
            a['changed_later']+=delayed
            a['either_correct']+=final or normal
            a['identical_ends']+=(off[3][-1][0]==on[3][-1][0]==7)
            a['matches_address']+=r['selected']==r['goal']
            a['wrong_with_good_location']+=(r['selected']==r['goal'] and not final)
            a['full_or_switch_good_with_wrong_location']+=(r['selected']!=r['goal'] and (normal or final))
            a['record_agreement']+=r['address'][-1]
            if not key.startswith('three/'):
                complete[key,r['panel'],r['group']].append((normal,first,final))
    for (k,_,_),bundle in complete.items():
        assert len(bundle)in (2,3)
        by[k]['groups']+=1
        for j,mode in enumerate(('base','only_opening','follow')):
            by[k]['groups_'+mode]+=all(s[j]for s in bundle)
    assert by['all']['follow']==results['stats']['all']['switch']
    medians={k:dict(zip(('difference','difference_with_opening','gate_plus_opening',
                         'retrieval_opening_switch'),[median(a)for a in zip(*v)],strict=True))for k,v in times.items()}
    print(folder.name,changes,by['all'],medians)
    for k,v in by.items():
        if k.startswith('three/'):print(k,v)
    c.save(folder/'delay.json',dict(parent=c.sha(folder/'results.json'),check=c.sha(__file__),
                                   changes=changes,stats=by,median_ns=medians))

if __name__=='__main__':
    assert __debug__
    audit(Path(sys.argv[1]).resolve())
