"""Replay raw compiled circuit traces by integer membership and original grades."""
import sys
import json
import re
from itertools import groupby
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from judge import B,HERE,SRC,vocab,sha,get,save,design
sys.path.insert(0,str(SRC/'binding'))
import fresh
P=HERE/'together'

def readlines(p):
    return list(map(json.loads,p.read_bytes().splitlines()))

def verify():
    seal=get(P/'sealed.json')
    assert all(sha(P/n)==v for n,v in seal['files'].items())
    freeze=get(P/'freeze.json')
    assert all(sha(k)==v for k,v in freeze['pins'].items())
    assert freeze['inputs']==sha(P/'inputs.json')
    table=vocab()
    old={}
    def add(p,y):
        assert old.setdefault(tuple(p),y)==y and y[-1]==7
    samples={}
    for name,start,n in [('order',0,400),('repetition',400,900)]:
        b=B/('binding-focus' if not start else 'binding-repetition')
        for i,x in enumerate(get(b/'freeze.json')['examples'][:n],start):
            samples[name,i]=x
    for x in readlines(SRC/'relations/turns.jsonl'):
        if x['kind']=='ordinary' and x['task'].startswith(('time_','route_')):
            r=get(B/'relations/raw'/f"{x['i']}.json")[0]
            add(r['prompt'],r['ids'])
            samples['relations',x['i']]=x
    for parent in [HERE/'run/lfm',HERE/'branch']:
        for filename in sorted(parent.glob('*.jsonl')):
            for r in readlines(filename):
                add(r[3],r[4])
    assert len(old)==2280
    def text(tokens):
        return b''.join(table[k][1] for k in tokens).decode()
    ranks={}
    for base in (HERE/'run/native', HERE/'contrast'):
        for path in base.glob('query-*.out'):
            q=path.with_suffix('').read_text()
            for row in path.read_text().splitlines():
                rank,z,i=map(int,row.split('|'))
                ranks[q,(base/f'ingest-{i}').read_text()]=z
    extra={}
    for p,seq,w in readlines(P/'steps.jsonl'):
        k=(tuple(p),tuple(seq))
        assert k not in extra and old[k[0]][:len(seq)]!=seq
        extra[k]=w
    used=set()
    def forecast(p,seq):
        v=old[tuple(p)]
        if v[:len(seq)]==seq:
            return v[len(seq)]
        k=(tuple(p),tuple(seq))
        used.add(k)
        return extra[k]
    output={}
    log=iter(readlines(P/'responses.jsonl'))
    counts=Counter()
    for name,i,p,views,posts,scores in get(P/'inputs.json'):
        x=samples[name,i]
        q=x['question']
        assert len(x['docs'])==2 and list(map(text,posts))==x['docs']
        assert scores==[ranks[q,d] for d in x['docs']]
        for prompt,docs in [(p,x['docs']), (views[0],x['docs'][:1]),(views[1],x['docs'][1:])]:
            assert prompt[0]==1 and text(prompt[1:]).encode()==fresh.prompt(
                dict(question=q,docs=docs),dict(history_ids=[],passage_ids=range(len(docs))))
        best=scores.index(max(scores))
        def reply(ids):
            assert ids[-1]==7 and not any(table[j][0] for j in ids[:-1])
            return text(ids[:-1])
        item={k:dict(text=reply(old[tuple(v)]),ids=old[tuple(v)]) for k,v in
              [('full',p),('focused',views[best])]}
        for k in ('together','inverted','separate'):
            panel,row,mode,pick,trace=next(log)
            assert (panel,row,mode,pick)==(name,i,k,best^(k=='inverted'))
            view=views[pick]
            independent=old[tuple(view)]
            a,b=map(set,(posts[pick],posts[1-pick]))
            members=a-b
            seq=[]
            changes=[]
            divergent=0
            for j,(g,m,bits,take,y) in enumerate(trace):
                assert forecast(p,seq)==g
                assert (forecast(view,seq) if k!='separate' else independent[min(j,len(independent)-1)])==m
                assert bits==(g in a)+2*(g in b)+4*(m in a)+8*(m in b)
                assert take==(g in members and m in members) and y==(m if take else g)
                assert (y==7)==(g==7)
                if g!=y:
                    changes.append([j,g,y])
                divergent+=independent[:j]!=seq
                seq.append(y)
            counts['decisions']+=len(trace)
            item[k]=dict(text=reply(seq),ids=seq,changes=changes,off_private=divergent)
        output[name,i]=(x,item)
    assert next(log,None) is None and len(output)==1868
    assert len(extra)==seal['new_steps'] and used==extra.keys()
    assert counts['decisions']==seal['counts']['decisions']
    prior=get(HERE/'branch/grades.json')
    grades={k:v['mark'] for k,v in prior.items()}
    grades.update({r['key']:r['grade'] for r in readlines(SRC/'relations/turns.jsonl')})
    sheet={}
    for (panel,i),(x,item) in output.items():
        for k,r in item.items():
            ans=r['text']
            if panel!='relations':
                grade=fresh.grade(x,ans)
                r['grade']='S' if grade=='correct' else grade
                bus=x['question'].split()[-2]
                doc=next(d for d in x['docs'] if d.startswith('On '))
                labels=re.findall(r'([A-Z]) (?:leaves )?at (\d\d:\d\d)',doc)
                assert dict(labels)[bus]==x['target']
                assert (grade=='correct')==bool(re.fullmatch(rf'(?:Bus )?{bus} (?:leaves|departs) at {x["target"]}\.',ans))
            else:
                info=dict(question=x['question'],passages=x['docs'],answer=ans,mark=None)
                key=design.digest(info)
                grade=design.literal(x,ans)
                if key in grades:
                    assert grade is None or grades[key]==grade
                    grade=grades[key]
                if grade is None:
                    sheet[key]=info
                    r['review']=key
                r['grade']=grade
                if k=='full':
                    assert x['answer']==ans and grade==x['grade']
    return output,sheet

def score(output):
    bypanel=defaultdict(list)
    rows=[]
    for (name,i),(x,it) in output.items():
        panel=x['task'].split('_')[0] if name=='relations' else name
        bypanel[panel].append((i,it))
        rows.append([name,i,it])
    save(P/'graded.json',rows)
    totals={}
    for panel,batch in bypanel.items():
        modes=list(batch[0][1])
        groups=defaultdict(list)
        for i,it in batch:
            if panel in ('time','route'):
                key=output['relations',i][0]['cell']
            else:
                n=4 if panel=='order' else 9
                key=(i//(2*n),i%n) if n==4 else ((i-400)//(2*n),(i-400)%n)
            groups[key].append(it)
        assert all(len(v)==2 for v in groups.values())
        approved=lambda it,k:it[k]['grade']=='S'
        stats={}
        for k in modes:
            r=Counter()
            for i,it in batch:
                a=approved(it,k)
                r['turns']+=1
                r['correct']+=a
                for other in ('full','focused','separate'):
                    r['gain_vs_'+other]+=a and not approved(it,other)
                    r['loss_vs_'+other]+=not a and approved(it,other)
                    r['different_'+other]+=it[k]['ids']!=it[other]['ids']
                r['swaps']+=len(it[k].get('changes',[]))
                r['text_tokens']+=len(it[k]['ids'])-1
                r['neither']+=all(it[k]['ids']!=it[c]['ids']for c in ('full','focused'))
            r['pairs']=len(groups)
            r['both']=sum(all(approved(it,k)for it in pair)for pair in groups.values())
            if panel in ('order','repetition'):
                n=4 if panel=='order' else 9
                r['all_variants']=sum(all(approved(it,k)for i,it in batch[j:j+n-1])for j in range(0,len(batch),n-1))
            stats[k]=dict(r)
        totals[panel]=stats
        print(panel,'turns, correct, both, gains/losses vs full, gains/losses vs focused, new texts vs full, neither, switched IDs')
        for k,r in stats.items():
            print(k,*[r[f]for f in ('turns','correct','both','gain_vs_full','loss_vs_full','gain_vs_focused','loss_vs_focused','different_full','neither','swaps')])
    joint=defaultdict(list)
    for (name,i),(x,it) in output.items():
        if name=='relations':
            joint[x['cell'],x['task'][-1]].append(it)
    assert len(joint)==384 and all(len(z)==2 for z in joint.values())
    mixed={k:sum(all(approved(it,k)for it in pair)for pair in joint.values())for k in modes}
    print('Same bus, both time and destination correct',mixed)
    save(P/'results.json',dict(capture=sha(P/'sealed.json'),summary=totals,paired=mixed,
         marks=sha(P/'graded.json'),review=sha(P/'review.json'),checker=sha(__file__)))
    print('Results',sha(P/'results.json'))

if __name__=='__main__':
    assert __debug__
    output,sheet=verify()
    if not (P/'review.json').exists():
        save(P/'review.json',sheet)
    assert get(P/'review.json')==sheet
    if sheet:
        print('New forms need review:',len(sheet),Counter(
            (r['question'],r['answer'])for _,r in sorted(sheet.items())))
    else:
        score(output)
