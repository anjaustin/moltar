"""Independent arithmetic, character spans, state transitions, grades and pairs.

For support of the previously unresolved answers use the original reviewers'
verdicts; only use the original whole-string grades on new literal replies.
Keep new unrecognized assertions for review before computing aggregates.
"""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import B,HERE,SRC,original,validate,sha,get,save,parts,vocab,lines,decode
from check import fresh,design
# Dialogue loads separate modules under the same names as verification.
for mod in ('audit','run'):
    sys.modules.pop(mod,None)
import why

def review(where):
    sealed=get(where/'sealed.json')
    assert all(sha(where/k)==v for k,v in sealed.items())
    meta=validate(where)
    device=meta['device']
    if device=='host':
        logs=lines(where/'raw')
    else:
        clean=get(where/'cleanup.json')
        assert clean['absent'] and clean['removed']==meta['staged'] and not (where/'owner.json').exists()
        assert all(clean['before'][k]==clean['after'][k]for k in ('identity','links','config','names'))
        assert sha(where/'freeze.json')==get(where/'setup.json')['freeze']
        logs=[]
        for k in range(0,len(meta['index']),16):
            st=get(where/f'{k}.state')
            assert st['Thermal Status']=='0' and st['BatteryLevelLow']=='false'
            logs.extend(lines(where/f'{k}.jsonl'))
    assert len(logs)==len(meta['index'])
    words,weights=why.checkpoint(B/'direct-02/train/full.model')
    table=vocab()
    def text(ids):return b''.join(table[i][1]for i in ids).decode()
    ledger=[]
    sheet={}
    for i,((test,index,x,old),row) in enumerate(zip(original(device),logs,strict=True)):
        ii,init,retrieval,opening,scores,address,p,first,second=row
        assert [test,index]==meta['index'][i] and i==ii and first[0]==i%2 and second[0]!=first[0]
        assert p==old[0] and min(init,retrieval,opening)>0
        docs=x['docs']
        query=why.A.build.tokens(x['question'])
        src=why.A.Evidence('\n'.join(docs))
        positions={(j,k):sum(why.profile(src,query,line,k,words,weights).values())for j,line in enumerate(src.lines)for k in range(len(line))}
        s,u=max(positions,key=positions.get)
        offset=sum(map(len,src.lines[:s]))+u
        spans=[(j,m.start())for j,d in enumerate(docs)for m in re.finditer(r'\w+|[^\w\s]',d.lower())]
        j,pos=spans[offset]
        seq=list(parts(table,p,docs))[j]
        addr=next(k for k in range(len(seq)) if len(text(seq[:k+1]))>pos)
        enabled=int(scores.index(max(scores))==j)
        assert address==[s,u,j,pos,addr,enabled]
        assert min(scores)>=0 and max(scores)<2**26
        raw,on=sorted((first,second))
        assert raw[0]==raw[2]==0 and on[0]==1 and on[2]>0
        base=[g for g,y,h,l,d in raw[3]]
        assert all(g==y and not(h or l or d) for g,y,h,l,d in raw[3])
        assert base==old[1],(test,index,base,old[1])
        baseline=decode(table,x['question'],docs,old)
        state=None
        closed=False
        selected=addr
        out=[]
        hits=[]
        changes=[]
        for k,(g,y,h,l,d)in enumerate(on[3]):
            if not changes:assert g==base[k]
            pool=state if state is not None else [t for t in range(1,len(seq)) if out and seq[t-1]==out[-1]]
            good=bool(enabled and not closed and selected in pool and len(pool)>1 and g in [seq[t]for t in pool])
            assert h==good and y==(seq[selected]if good else g) and (g==7)==(y==7)
            if good:
                hits.append(k)
                selected+=1
            same=[t for t in pool if seq[t]==y]
            more=good and len(same)>1
            closed=closed or ((state is not None or good)and not more)
            state=[t+1 for t in same if t+1<len(seq)] if more else None
            assert (more,closed)==(l,d)
            if y!=g:changes.append([k,g,y])
            out.append(y)
        assert out[-1]==7 and [t for t in out if table[t][0]]==[7]
        ans=text(out[:-1])
        bus=x['bus']
        if test=='fresh':
            target=x['target']
            group=str(index//2)
            form='pair'
            before=fresh.grade(x,baseline)=='correct'
            after=fresh.grade(x,ans)=='correct'
        else:
            form=x['form']
            if test=='27':
                target=x['times'][x['pos']]
                group=design.digest(docs)
                before=x['grade']=='S'
            else:
                group=str(index//2)
                before=x['grades']['time_'+bus]=='S'
                clocks=x.get('clocks',['14:06','14:42'])
                target=None if form=='unknown' else clocks[(bus=='M')^x['bits'][0]^(form=='reversed')]
            if design.time_field(baseline,bus) is not None:
                assert before==(design.time_field(baseline,bus)==target)
            val=design.time_field(ans,bus)
            if val is not None:after=val==target
            elif ans==baseline:after=before
            else:
                item=dict(question=x['question'],passages=docs,answer=ans,mark=None)
                key=design.digest(item)
                sheet[key]=item
                after=key
        ledger.append(dict(panel=test,form=form,index=index,group=group,requested=bus,goal=target,
           docs=docs,base=baseline,switched=ans,before=before,after=after,ids=out,
           scores=scores,address=address,hits=hits,changes=changes,selected=docs[j][pos:pos+5],
           times=dict(retrieval=retrieval,opening=opening,plain=raw[1],switched=on[1],gate=on[2],init=init)))
    return ledger,sheet

def score(where,ledger):
    counts=defaultdict(Counter)
    groups=defaultdict(list)
    for r in ledger:
        assert type(r['after'])==bool
        name=r['panel']
        for label in ['all',name,name+'/'+r['form']]:
            c=counts[label]
            c['questions']+=1
            c['base']+=r['before']
            c['switch']+=r['after']
            c['gain']+=not r['before'] and r['after']
            c['lose']+=r['before'] and not r['after']
            c['wrong_to_wrong']+=not (r['before'] or r['after']) and r['base']!=r['switched']
            c['enabled']+=r['address'][-1]
            c['located']+=r['selected']==r['goal']
            c['active']+=bool(r['hits'])
            c['changed']+=bool(r['changes'])
            c['delayed']+=bool(r['changes'] and r['changes'][0][0]>r['hits'][0])
            c['changed_tokens']+=len(r['changes'])
            c['colbert_picks_second']+=r['scores'][1]>r['scores'][0]
            groups[label,name,r['group']].append(r)
    for (label,name,group),bundle in groups.items():
        assert len(bundle)==(3 if name=='27' and bundle[0]['form']=='three' else 2)
        c=counts[label]
        c['groups']+=1
        c['complete_before']+=all(r['before']for r in bundle)
        c['complete_after']+=all(r['after']for r in bundle)
    save(where/'graded.json',ledger)
    times={k:median(r['times'][k]for r in ledger)for k in ledger[0]['times']}
    times['reader_and_gate']=median(r['times']['opening']+r['times']['gate']for r in ledger)
    print('Medians, ns',times)
    print('panel n baseline switched gains losses located active changed delayed groups complete before complete after')
    for label,c in counts.items():
        print(label,*[c[k] for k in ('questions','base','switch','gain','lose','located','active','changed','delayed','groups','complete_before','complete_after')])
    save(where/'results.json',dict(capture=sha(where/'sealed.json'),review=sha(where/'review.json'),
        samples=sha(where/'graded.json'),check=sha(__file__),median_ns=times,stats=counts))
    print('Verified',sha(where/'results.json'))

if __name__=='__main__':
    assert __debug__
    p=Path(sys.argv[1]).resolve()
    a,b=review(p)
    if not (p/'review.json').exists():save(p/'review.json',b)
    assert get(p/'review.json')==b
    if b:
        print('Review before scoring',len(b),Counter(x['answer']for x in b.values()))
    else:score(p,a)
