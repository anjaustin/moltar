"""Independent ID, address and original CoQA score audit for first_qa."""
import sys
from collections import Counter,defaultdict
from pathlib import Path
from math import fsum
sys.path.insert(0,str(Path(__file__).resolve().parent))
from first_qa import sha,get,save,HERE,w,B,read,source,vocab,OP,P
from score_direct import normalize,f1,SHORT

def score(out):
    receipt=get(out/'sealed.json')
    assert all(sha(out/k)==h for k,h in receipt['files'].items())
    assert all(sha(k)==h for k,h in get(out/'freeze.json')['sources'].items())
    assert all(sha(P/k)==h for k,h in get(P/'sealed.json').items())
    table=vocab()
    decisions=iter(read(P/'ids'))
    metrics=defaultdict(Counter)
    overlaps=defaultdict(list)
    rows=[]
    seen=0
    terms=0
    for index,(test,(at,s,e,p),(story,q,off),entry)in enumerate(zip(
                w.A.build.dataset(B,'validation'),read(out/'input'),source(),read(out/'raw'),strict=True)):
        assert test['story']==story and test['questions'][0]==q and off==at
        ref=test['answers']['input_text'][0]
        doc=next(decisions)
        assert p[s:e]==doc and entry[0]==index
        for _ in test['questions']:next(decisions)
        loc=entry[1]
        data=[table[x][1]for x in doc]
        assert b''.join(data)==story.encode() and len(b''.join(data[:loc]))<=at<len(b''.join(data[:loc+1]))
        gold=normalize(ref)
        states={}
        baseline=[]
        trial={}
        assert list(entry[2])==['full','follow','next','synchronized_space']
        for mode,trace in entry[2].items():
            ids=[]
            hits=[]
            edits=[]
            pos=loc+int(mode in ('next','synchronized_space'))
            active=None
            done=False
            for k,(g,y,h,l,d)in enumerate(trace):
                assert states.setdefault(tuple(ids),g)==g
                terms+=1
                pool=[]
                if mode!='full' and not done and ids:
                    if active is not None:pool=active
                    elif mode=='synchronized_space':
                        if k==1:
                            pool=[j+1 for j,b in enumerate(data[:-1])if (b[1:] if b[:1]==b' 'else b)==table[ids[0]][1]]
                    else:pool=[j for j in range(1,len(doc))if doc[j-1]==ids[-1]]
                hit=len(pool)>1 and pos in pool and g in {doc[j]for j in pool}
                assert (h,y)==(hit,doc[pos]if hit else g)
                if hit:
                    hits.append(k)
                    pos+=1
                matches=[j for j in pool if doc[j]==y]
                more=hit and len(matches)>1
                if (hit or active is not None)and not more:done=True
                assert (l,d)==(more,done) and (y==7)==(g==7)
                active=[j+1 for j in matches if j+1<len(doc)]if more else None
                if g!=y:edits.append([k,g,y])
                ids.append(y)
            assert ids[-1]==7 and [x for x in ids if table[x][0]]==[7]
            raw=b''.join(table[k][1]for k in ids[:-1])
            invalid=False
            try:text=raw.decode()
            except UnicodeDecodeError:
                invalid=True
                text=raw.decode(errors='replace')
            pred=normalize(text)
            exact=not invalid and pred==gold
            overlap=0 if invalid else f1(pred,gold)
            if mode=='full':baseline=ids
            assert (baseline!=ids)==bool(edits)
            trial[mode]=dict(text=text,ids=ids,hits=hits,edits=edits,exact=exact,f1=overlap,invalid=invalid)
            r=metrics[mode]
            r['n']+=1
            r['invalid_utf8']+=invalid
            r['end']+=ids[-1]==7
            r['exact']+=exact
            r['content']+=gold not in SHORT
            r['correct_content']+=gold not in SHORT and exact
            r['changed']+=bool(edits)
            r['hits']+=bool(hits)
            r['changed_ids']+=len(edits)
            r['gain']+=exact and not trial['full']['exact']
            r['loss']+=not exact and trial['full']['exact']
            r['better_overlap']+=overlap>trial['full']['f1']
            r['worse_overlap']+=overlap<trial['full']['f1']
            overlaps[mode].append(overlap)
        seen+=len(states)
        rows.append(trial)
    assert len(rows)==500 and next(decisions,None)is None
    assert (seen,terms)==(receipt['counts']['cpu'],receipt['counts']['observations'])
    for mode,r in metrics.items():
        r['f1']=fsum(overlaps[mode])/r['n']
        print(mode,dict(r))
    save(out/'graded.json',rows)
    save(out/'results.json',dict(samples=sha(out/'graded.json'),source=sha(__file__),capture=sha(out/'sealed.json'),results=metrics))

if __name__=='__main__':
    assert __debug__
    score(HERE/sys.argv[1])
