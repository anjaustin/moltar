"""Verify the learned address gate independently, including all off-path decisions."""
import sys
import re
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check import HERE,SRC,B,readlines,get,save,sha,vocab,design,fresh
P=HERE/'follow'

def grade():
    seal=get(P/'sealed.json')
    assert all(sha(P/k)==v for k,v in seal['files'].items())
    meta=get(P/'freeze.json')
    assert meta['code']==sha(HERE/'follow.py') and meta['inputs']==sha(P/'inputs.json')
    assert meta['opening']==sha(HERE/'opening/records.json')
    table=vocab()
    def text(ids):return b''.join(table[k][1]for k in ids).decode()
    xs={}
    logs=[]
    for name,start,n,m in [('order',0,400,'focus'),('repetition',400,900,'repetition')]:
        src=B/('binding-'+m)
        for i,x in enumerate(get(src/'freeze.json')['examples'][:n],start):
            if len(x['docs'])==2:
                xs[name,i]=x
        count=16 if m=='focus' else 18
        logs.extend(row for i in range(n//count)for row in readlines(src/f'host-{i}.jsonl')[:count])
    rel=readlines(SRC/'relations/turns.jsonl')
    at={}
    for x in rel:
        if x['kind']=='ordinary' and x['task'].startswith(('time_','route_')):
            at[x['i']]=len(at)
            xs['relations',x['i']]=x
    old={}
    for k,v in get(HERE/'branch/grades.json').items():
        old[k]=v['mark']
    old.update({x['key']:x['grade'] for x in rel})
    new={}
    for prompt,seq,w in readlines(P/'steps.jsonl'):
        key=(tuple(prompt),tuple(seq))
        assert key not in new
        new[key]=w
    seen=set()
    openings={k:[tuple(map(int,s.split()))for s in (HERE/'opening'/('train-'+k+'.txt')).read_text().splitlines()]
              for k in ('contrast','time')}
    native={}
    for folder in (HERE/'run/native',HERE/'contrast'):
        for q in folder.glob('query-*.out'):
            by_id={int(k):int(v)for _,v,k in map(lambda x:x.split('|'),q.read_text().splitlines())}
            native[q.with_suffix('').read_text()]={(folder/f'ingest-{j}').read_text():v for j,v in by_id.items()}
    raw=iter(readlines(P/'answers.jsonl'))
    out={}
    sheet={}
    steps=0
    for name,i,p,doc,addr,agree in get(P/'inputs.json'):
        x=xs[name,i]
        if name=='relations':
            rec=get(B/'relations/raw'/f'{i}.json')[0]
            assert rec['prompt']==p
            base=rec['ids']
            _,chosen,unit=openings['contrast'][at[i]]
        else:
            assert p==logs[i][3]
            base=logs[i][4]
            _,chosen,unit=openings['time'][i]
        assert x['docs'][chosen]==text(doc)
        scores=[native[x['question']][d] for d in x['docs']]
        assert (scores.index(max(scores))==chosen)==bool(agree)
        words=list(re.finditer(r'\w+|[^\w\s]',text(doc).lower()))
        assert len(text(doc[:addr]))<=words[unit].start()<len(text(doc[:addr+1]))
        results={'full':dict(ids=base)}
        for mode in ('follow','opening','unconfirmed','first'):
            a,b,m,trace=next(raw)
            assert (a,b,m)==(name,i,mode)
            selected=addr
            active=set()
            live=done=False
            ids=[]
            changes=[]
            hits=[]
            for j,(g,y,t,h,d,mask,ptr) in enumerate(trace):
                steps+=1
                if base[:j]==ids:
                    assert g==base[j]
                else:
                    key=(tuple(p),tuple(ids))
                    assert new[key]==g
                    seen.add(key)
                pool=active if live else {z+1 for z,v in enumerate(doc[:-1]) if ids and ids[-1]==v}
                hit=bool(agree or mode=='unconfirmed') and not done and selected in pool and len(pool)>1 and any(doc[k]==g for k in pool)
                if hit:
                    if mode=='first' and not live:
                        selected=min(pool)
                    hits.append(j)
                assert y==(doc[selected] if hit else g)
                assert bool(t)==hit and (g==7)==(y==7)
                if g!=y:
                    changes.append([j,g,y])
                viable={k for k in pool if doc[k]==y}
                extend=hit and mode!='opening' and len(viable)>1
                done=done or ((live or hit) and not extend)
                live=extend
                active={k+1 for k in viable if k+1<len(doc)}
                selected+=int(hit)
                assert (live,done)==(bool(h),bool(d))
                assert sum(1<<k for k in active)==mask
                assert ptr==(1<<selected if selected<len(doc)else 0)
                ids.append(y)
            results[mode]=dict(ids=ids,hits=hits,changes=changes)
        for k,r in results.items():
            ids=r['ids']
            assert ids[-1]==7 and not any(table[t][0]for t in ids[:-1])
            ans=r['text']=text(ids[:-1])
            if name=='relations':
                item=dict(question=x['question'],passages=x['docs'],answer=ans,mark=None)
                key=design.digest(item)
                label=design.literal(x,ans)
                if key in old:
                    assert label is None or old[key]==label
                    label=old[key]
                if label is None:
                    sheet[key]=item
                    r['review']=key
                if k=='full':
                    assert ans==x['answer'] and label==x['grade']
                r['grade']=label
            else:
                grade=fresh.grade(x,ans)
                r['grade']='S' if grade=='correct' else grade
                assert (grade=='correct')==bool(re.fullmatch(
                    rf"(?:Bus )?{x['bus']} (?:leaves|departs) at {x['target']}\.",ans))
        out[name,i]=(x,results)
    assert steps==seal['counts']['decisions'] and next(raw,None) is None
    assert seen==new.keys() and len(seen)==seal['new'] and len(out)==1868
    return out,sheet

def score(output):
    modes=('full','follow','opening','unconfirmed','first')
    panels=defaultdict(list)
    paired=defaultdict(list)
    ledger=[]
    for (name,i),(x,it) in output.items():
        k=x['task'][:-2] if name=='relations' else name
        if name=='relations':
            paired[x['cell'],x['task'][-1]].append(it)
        panels[k].append((i,x,it))
        ledger.append([name,i,it])
    save(P/'graded.json',ledger)
    ok=lambda item,mode:item[mode]['grade']=='S'
    scores={}
    for k,rows in panels.items():
        groups=defaultdict(list)
        variants=defaultdict(list)
        for i,x,it in rows:
            if k in ('order','repetition'):
                step,off=(4,0) if k=='order'else (9,400)
                pair=((i-off)//(2*step),x['mode'])
                variants[(i-off)//step].append(it)
            else:
                pair=x['cell']
            groups[pair].append(it)
        assert all(len(v)==2 for v in groups.values())
        print(k,'correct, gains, losses, both, all variants, activated, changed, changes after initial match')
        scores[k]={}
        for mode in modes:
            s=Counter()
            for i,x,it in rows:
                r=it[mode]
                a=ok(it,mode)
                s['total']+=1
                s['correct']+=a
                s['gain']+=a and not ok(it,'full')
                s['loss']+=not a and ok(it,'full')
                s['active']+=bool(r.get('hits'))
                s['changed']+=r['ids']!=it['full']['ids']
                s['after_opening']+=bool(r.get('changes') and r['changes'][0][0]>r['hits'][0])
                s['off_form']+=r['grade']=='other'
                s['ids']+=len(r['ids'])
            s['both']=sum(all(ok(r,mode)for r in a) for a in groups.values())
            s['pairs']=len(groups)
            s['all']=sum(all(ok(r,mode)for r in a) for a in variants.values())
            scores[k][mode]=dict(s)
            print(mode,*[s[n]for n in ('correct','gain','loss','both','all','active','changed','after_opening')])
    mixed={k:sum(all(ok(y,k)for y in row)for row in paired.values())for k in modes}
    print('Same bus, both answers',mixed)
    save(P/'results.json',dict(summary=scores,same_bus=mixed,graded=sha(P/'graded.json'),
         checker=sha(__file__),capture=sha(P/'sealed.json'),review=sha(P/'review.json')))
    print('Results',sha(P/'results.json'))

if __name__=='__main__':
    assert __debug__
    out,sheet=grade()
    if not (P/'review.json').exists():
        save(P/'review.json',sheet)
    assert get(P/'review.json')==sheet
    if sheet:
        print('Separate review:',len(sheet),Counter((v['question'],v['answer'])for k,v in sorted(sheet.items())))
    else:
        score(out)
