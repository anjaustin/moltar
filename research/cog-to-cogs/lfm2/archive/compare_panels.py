"""Join the sealed policies only after grading each independently.

Check pair construction from the two original sources, compare exact
natural outputs and count both a correct first number and complete
success. The same bus/route answers have a different paired endpoint
from the two sides of an order swap.
"""
import sys
from pathlib import Path
from collections import Counter,defaultdict
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check import HERE,SRC,B,readlines,sha,get,save,design,vocab

def load(where):
    m=get(where/'results.json')
    assert m['capture']==sha(where/'sealed.json') and m['review']==sha(where/'review.json')
    assert m.get('graded',m.get('marks'))==sha(where/'graded.json')
    if get(where/'review.json'):
        assert all(sha(where/k)==v for k,v in get(where/'graded.lock').items())
    out={(k,i):d for k,i,d in get(where/'graded.json')}
    assert len(out)==1868
    return out,m

def questions():
    for k,s,n,f in [('order',0,400,'focus'),('repetition',400,900,'repetition')]:
        for i,x in enumerate(get(B/('binding-'+f)/'freeze.json')['examples'][:n],s):
            if len(x['docs'])==2:yield (k,i),x
    for x in readlines(SRC/'relations/turns.jsonl'):
        if x['kind']=='ordinary' and x['task'].startswith(('time_','route_')):
            yield ('relations',x['i']),x

def aggregate(combined):
    fs=HERE/'follow'
    first,primary=load(fs)
    files={'follow':sha(fs/'results.json')}
    if combined:
        second,secondary=load(HERE/'together')
        assert first.keys()==second.keys()
        files['together']=sha(HERE/'together/results.json')
    active=dict(questions())
    assert first.keys()==active.keys()
    table=vocab()
    groups=defaultdict(list)
    reports=defaultdict(lambda:defaultdict(Counter))
    labels={}
    for tag,x in active.items():
        group,i=tag
        panel=group if group!='relations' else x['task'][:-2]
        arms=first[tag].copy()
        if combined:
            assert second[tag]['full']==arms['full']
            arms.update(second[tag])
        if panel in ('time','route'):
            target=design.gold(x)
            assert target==design.solve(x['docs'])[int(panel=='route')][x['task'][-1]]
            key=panel,x['cell']
            assert arms['full']['text']==x['answer'] and arms['full']['grade']==x['grade']
        else:
            target=x['target']
            key=panel,x['question'],x['mode'],tuple(sorted(x['times']))
            schedule=next(y for y in x['docs']if y.startswith('On '))
            assert dict(re.findall(r'\b([A-Z]) (?:leaves )?at (\d\d:\d\d)',schedule))[x['bus']]==target
        groups[key].append((tag,target))
        assert arms['unconfirmed']['ids']==arms['follow']['ids']
        ok=lambda mode:arms[mode]['grade']=='S'
        labels[tag]={k:ok(k)for k in arms}
        for name,a in arms.items():
            assert a['ids'][-1]==7 and [t for t in a['ids']if table[t][0]]==[7]
            assert a['text']==b''.join(table[t][1]for t in a['ids'][:-1]).decode()
            if group!='relations':
                supported=bool(re.fullmatch(rf"(?:Bus )?{x['bus']} (?:leaves|departs) at {target}\.",a['text']))
                assert ok(name)==supported
            else:
                v=design.literal(x,a['text'])
                if v is not None:assert v==a['grade']
            for sub in [panel,'all']+([]if panel=='route'else ['all_time']):
                s=reports[sub][name]
                s['n']+=1
                s['correct']+=ok(name)
                s['natural']+=a['ids'][-1]==7
                s['token_count_through_EOG']+=len(a['ids'])
                for ref in ('full','opening','follow')+(('focused','together') if combined else ()):
                    s['gain_vs_'+ref]+=ok(name) and not ok(ref)
                    s['loss_vs_'+ref]+=not ok(name) and ok(ref)
                    s['diff_vs_'+ref]+=a['ids']!=arms[ref]['ids']
                if panel!='route':
                    clocks=re.findall(r'\d\d:\d\d',a['text'])
                    right=clocks[:1]==[target]
                    s['right_first_clock']+=right
                    s['right_first_clock_bad_reply']+=right and not ok(name)
                    s['missing_target']+=target not in a['text']
                if 'changes' in a and a['changes']:
                    start=a['changes'][0][0]
                    s['interventions']+=len(a['changes'])
                    s['different_later']+=a['ids'][start+1:]!=arms['full']['ids'][start+1:]
                    if 'hits' in a:
                        delay=start-a['hits'][0]
                        s['delay_'+str(delay)]+=1
                        s['gain_at_delay_'+str(delay)]+=ok(name) and not ok('full')
                        s['loss_at_delay_'+str(delay)]+=not ok(name) and ok('full')
    for key,items in groups.items():
        (a,x),(b,y)=items
        assert x!=y
        panel=key[0]
        if panel in ('order','repetition'):
            assert active[a]['question']==active[b]['question']
            assert active[a]['mode']==active[b]['mode']
        else:
            assert active[a]['docs']==active[b]['docs'] and active[a]['task']!=active[b]['task']
        for sub in [panel,'all']+([] if panel=='route'else ['all_time']):
            for name in labels[a]:
                s=reports[sub][name]
                s['pairs']+=1
                s['both']+=labels[a][name] and labels[b][name]
    for panel in ('order','repetition','time','route'):
        for name,s in reports[panel].items():
            t=(primary if name in next(iter(first.values()))else secondary)['summary'][panel][name]
            assert (t['correct'],t['both'],t['pairs'])==(s['correct'],s['both'],s['pairs'])
    for k,v in reports['all_time'].items():
        print(k,'time n, complete, paired, improved, lost, right clock, right clock but failed, changed suffix:',
          *(v[t]for t in ('n','correct','both','gain_vs_full','loss_vs_full','right_first_clock','right_first_clock_bad_reply','different_later')))
    path=HERE/('joint.json' if combined else 'primary.json')
    save(path,dict(code=sha(__file__),sources=files,stats=reports))
    print(sha(path))

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('primary','joint')
    aggregate(sys.argv[1]=='joint')
