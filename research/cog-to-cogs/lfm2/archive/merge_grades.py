"""Check path identity, earliest decision and original grades independently."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare_panels import HERE,get,save,sha,load,questions,readlines

def grade(d):
    seal=get(d/'sealed.json')
    assert all(sha(d/k)==v for k,v in seal['files'].items())
    assert all(sha(k)==v for k,v in get(d/'freeze.json')['code'].items())
    a,_=load(HERE/'follow')
    b,_=load(HERE/'together')
    enabled={(k,i):e for k,i,_,_,_,e in get(HERE/'follow/inputs.json')}
    examples=dict(questions())
    catalog=defaultdict(lambda:defaultdict(Counter))
    pairs=defaultdict(list)
    counted=Counter()
    for k,i,name,latch,seq in readlines(d/'traces'):
        tag=k,i
        r=examples[tag]
        panel=r['task'][:-2]if k=='relations'else k
        A,B=a[tag]['follow'],b[tag]['together']
        full=a[tag]['full']
        assert b[tag]['full']==full
        end=len(full['ids'])
        if name=='source':
            use_a=bool(enabled[tag])
            at=0
        else:
            x=A['hits']if name=='event'else [v[0]for v in A['changes']]
            y=[v[0]for v in B['changes']]
            l=min(x,default=end)
            h=min(y,default=end)
            at=min(l,h)
            use_a=(l<h or (l==h and name!='reverse'))
        if at==end:
            assert latch is None and A['ids']==B['ids']==seq
        else:assert latch[:2]==[at,int(use_a)]
        selected=A if use_a else B
        assert seq==selected['ids'] and seq[:at]==full['ids'][:at] and seq[-1]==7
        if A['ids']==B['ids']:assert A['grade']==B['grade']
        good=selected['grade']=='S'
        counted[name]+=len(seq)
        for sub in [panel,'all']+(['all_time']if panel!='route'else []):
            z=catalog[sub][name]
            z['n']+=1
            z['correct']+=good
            z['latched_address']+=latch is not None and use_a
            z['latched_double']+=latch is not None and not use_a
            z['before_first_edit']+=latch is not None and at<len(full['ids']) and seq[at]==full['ids'][at]
            z['either_correct']+=A['grade']=='S' or B['grade']=='S'
            for title,v in [('full',full),('follow',A),('together',B)]:
                z['different_'+title]+=v['ids']!=seq
                z['gain_vs_'+title]+=good and v['grade']!='S'
                z['loss_vs_'+title]+=not good and v['grade']=='S'
        if k=='relations':
            pairs[name,r['cell'],r['task'][-1]].append(good)
    assert counted==seal['decisions'] and len(pairs)==4*384 and all(len(z)==2 for z in pairs.values())
    both=Counter()
    for (name,cell,bus),v in pairs.items():both[name]+=all(v)
    print('Same bus, both answers',both)
    for group in ('all','all_time','route','time'):
        print(group,'n, correct, gains/losses, different from position, from double, either choice succeeds')
        for mode,v in catalog[group].items():print(mode,*(v[k]for k in ('n','correct','gain_vs_full','loss_vs_full',
               'different_follow','different_together','either_correct')))
    save(d/'results.json',dict(code=sha(__file__),capture=sha(d/'sealed.json'),source=sha(HERE/'joint.json'),
         summary=catalog,paired=both))

if __name__=='__main__':
    assert __debug__
    grade(HERE/'merge-01')
