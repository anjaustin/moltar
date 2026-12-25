"""Reconcile the sealed selections, single-source replies and full replays."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import ARMS, B, D, P, get, ledger, save, sha, verify
sys.path.insert(0,str(D))
import attention
# Dialogue and verification each have their own audit and run modules.
for module in ('audit', 'run'):
    sys.modules.pop(module, None)
sys.path.insert(0,str(P))
import fresh

def verify_captures(out):
    verify(out)
    receipts = {}
    for kind in ('native','train','cells','lfm'):
        d=out/kind
        path=out/(kind+'.json')
        receipts[kind]=sha(path)
        assert get(path)==dict(freeze=sha(out/'freeze.json'),files={
            str(k.relative_to(d)):sha(k) for k in d.rglob('*') if k.is_file()})
    assert receipts['train']==receipts['cells']
    return dict(captures=receipts,freeze=sha(out/'freeze.json'),score=sha(__file__),
                attention=sha(D/'attention.py'),grader=sha(P/'fresh.py'))

def read_choices(out,cases):
    # Independent integer sums from the original CoQA checkpoints.
    paths=B/'direct-02/train'
    full,weak=(attention.checkpoint(paths/(key+'.model')) for key in ('full','answer'))
    assert full[0]==weak[0]
    ids={w:i for i,w in enumerate(full[0])}
    readers={k:attention.replies(out/'train'/(k+'.bin')) for k in ARMS}
    n=out/'native'
    docs=sorted(set(d for q,doc in cases for d in doc))
    qlist=sorted(set(q for q,doc in cases))
    assert all((n/'index'/f'chunk_{i}.txt').read_text()==d for i,d in enumerate(docs))
    ranked={}
    for i,q in enumerate(qlist):
        assert q==(n/f'query-{i}').read_text()
        scores=[list(map(int,s.split('|'))) for s in (n/f'query-{i}.out').read_text().splitlines()]
        assert sorted(k for j,z,k in scores)==list(range(len(docs)))
        assert sorted(scores,key=lambda a:(-a[1],a[2]))==scores
        for j,z,k in scores:
            ranked[q,docs[k]]=z
    result=[]
    for question,records in cases:
        mem=attention.Evidence('\n'.join(records))
        q=attention.build.tokens(question)
        assert mem.lines==[attention.build.tokens(d) for d in records]
        old,_=mem.prompt(q)
        opts=list(attention.candidates(mem,q,0,attention.ABSENT,old,ids))
        weight=[[sum(w.get(pin,0) for pin in pins) for pins in opts] for w in (full[4],weak[4])]
        v=[ranked[question,d] for d in records]
        first=lambda xs: xs.index(max(xs))
        a=dict(full=first(weight[0]),answer=first(weight[1]),lexical=old,
               colbert=first(v),first=0,last=len(records)-1,base=None)
        for k,it in readers.items():
            assert next(it)[0]==a[k]
        a['agreement']=a['full'] if a['full']==a['colbert'] else None
        result.append(dict(choice=a,weights=weight,scores=v))
    assert all(next(it,None) is None for it in readers.values())
    return result

def grade(x,text):
    result=fresh.grade(x,text)=='correct'
    assert result==bool(re.fullmatch(rf"(?:Bus )?{x['bus']} (?:leaves|departs) at {x['target']}\.",text))
    return result

def report(out):
    receipts=verify_captures(out)
    cases,_,prompts=ledger()
    assert get(out/'cases.json')==[[q,list(d)] for q,d in cases]
    assert get(out/'prompts.json')==[[q,list(d)] for q,d in prompts]
    picks=read_choices(out,cases)
    by_key={k:i for i,k in enumerate(prompts)}
    records=[json.loads(v) for f in sorted((out/'lfm').glob('*.jsonl')) for v in f.read_bytes().splitlines()]
    assert len(records)==len(prompts)==len(by_key)
    assert all(ids[-1]==7 and not {2,7}.intersection(ids[:-1]) for r,s,t,p,ids,b in records)
    original=[]
    examples=[]
    for panel,n,batches,k in [('focus',400,25,16),('repetition',900,50,18)]:
        parent=B/('binding-'+panel)
        examples.extend(get(parent/'freeze.json')['examples'][:n])
        for j in range(batches):
            original.extend(json.loads(v) for v in (parent/f'host-{j}.jsonl').read_bytes().splitlines()[:k])
    assert len(original)==len(examples)==len(cases)==1300
    changed=[i for i,r in enumerate(original) if r!=records[i]]
    print('Original rows reproduced:',len(cases)-len(changed),'differences',changed[:30])
    assert not changed
    for i,((q,docs),x,y) in enumerate(zip(cases,examples,picks,strict=True)):
        assert q==x['question'] and list(docs)==x['docs']
        table,=[j for j,d in enumerate(docs) if d.startswith("On today's schedule ")]
        assert records[i][1]==1<<table
        y['choice']['timetable']=table
        # The literal-overlap control has no positive rarity weight on a
        # one-record story. The initial analysis indexed its ABSENT sentinel
        # as a document. Preserve that abstention and leave its grade absent.
        assert (y['choice']['lexical']==attention.ABSENT)==(len(docs)==1)
        y['index']={k:by_key[q,docs if v is None else (docs[v],)]for k,v in y['choice'].items()
                    if v!=attention.ABSENT}
        y['right']={k:grade(x,bytes.fromhex(records[v][5]).decode())for k,v in y['index'].items()}
        y['time_record']=table
    def panel_result(start,end,stride,upto):
        active=[i for i in range(start,end) if (i-start)%stride in upto]
        pairs=[(i,i+stride) for i in active if (i-start)//stride%2==0]
        assert all(examples[i]['target']!=examples[j]['target'] and cases[i][0]==cases[j][0] and
                   examples[i]['mode']==examples[j]['mode'] for i,j in pairs)
        assert 2*len(pairs)==len(active)
        data={}; right=lambda i,k:picks[i]['right'][k]
        for k in picks[0]['choice']:
            missing=sum(k not in picks[i]['right'] for i in active)
            if missing:
                assert k=='lexical' and missing==len(active) and list(upto)==[stride-1]
                data[k]=dict(no_selection=missing)
                continue
            data[k]=dict(correct=sum(right(i,k) for i in active),
                both=sum(right(i,k) and right(j,k) for i,j in pairs),
                gained=sum(right(i,k) and not right(i,'base') for i in active),
                lost=sum(right(i,'base') and not right(i,k) for i in active),
                timetable_only=sum(picks[i]['choice'][k]==picks[i]['time_record'] for i in active),
                both_sources=sum(picks[i]['choice'][k] is None for i in active),
                distinct_inputs=len(set(picks[i]['index'][k] for i in active)),
                all_variants=sum(all(right(i+m,k) for m in upto) for i in range(start,end,stride)))
        return dict(turns=len(active),pairs=len(pairs),scores=data,
                    colbert_ties=sum(len(set(picks[i]['scores']))<len(cases[i][1])for i in active),
                    full_ties=sum(len(set(picks[i]['weights'][0]))<len(cases[i][1])for i in active))
    data={}
    for key,start,end,n in [('focus',0,400,4),('repetition',400,1300,9)]:
        data[key]=panel_result(start,end,n,range(n-1))
        data[key+'_single']=panel_result(start,end,n,[n-1])
        for j in range(n-1):
            data[key+'_'+examples[start+j]['mode']]=panel_result(start,end,n,[j])
        print(key,'two records',data[key]['turns'],'(correct, pairs, gained, lost, timetable only, both sources, distinct inputs, all variants)')
        for k,v in data[key]['scores'].items():
            print(k,*v.values())
        print(key,'single control',data[key+'_single']['scores']['base']['correct'])
    save(out/'choices.json',picks)
    assert verify_captures(out)==receipts
    save(out/'results.json',dict(receipts=receipts,choices=sha(out/'choices.json'),reproduced=len(original),
                                 distinct=len(records),panels=data))
    print('results',sha(out/'results.json'))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    report(Path(sys.argv[1]).resolve())
