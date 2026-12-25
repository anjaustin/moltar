"""Verify the completed-response matches separately from CoQA scoring."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
from math import fsum
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from whole import get,save,sha,rows,OUT,pins,w,B,QA,ARCHIVE
from score_direct import normalize,f1,SHORT

def contains(a,b):
    return bool(a) and any(b[j:j+len(a)]==a for j in range(len(b)-len(a)+1))

def score():
    assert all(sha(OUT/k)==s for k,s in get(OUT/'sealed.json')['files'].items())
    assert get(OUT/'freeze.json')['pins']==pins()
    data=list(rows())
    log=get(OUT/'outputs.json')
    assert len(data)==len(log)==500
    for j,(pair,src)in enumerate(data):
        primary,alternate=pair
        for q,obs in zip(log[j][4:],src[1:],strict=True):
            assert q==(contains(alternate,obs)and not contains(primary,obs))
        for other,(_,texts) in zip(log,data,strict=True):
            a,b,first,second=[(z>>j)&1 for z in other[:4]]
            assert a==contains(primary,texts[0]) and b==contains(alternate,texts[0])
            assert first==(b and not a) and second==(b or not a)
    summary=defaultdict(Counter)
    scores=defaultdict(list)
    items=[]
    shuffled=[[]for _ in range(len(data))]
    lengths=defaultdict(list)
    for j,((pair,_),ref,outs)in enumerate(zip(data,w.A.build.dataset(B,'validation'),get(QA/'graded.json'),strict=True)):
        answer=ref['answers']['input_text'][0]
        gold=normalize(answer)
        lengths['reference'].append(len(gold.split()))
        candidates=[normalize(' '.join(v))for v in pair]
        p,b,choice,reverse=[(v>>j)&1 for v in log[j][:4]]
        paths=dict(full_reader=0,answer_reader=1,witness=choice,reverse_tie=reverse,
                   question=log[j][4],story=log[j][5],shorter=int(len(pair[1])<len(pair[0])))
        texts={k:candidates[v]for k,v in paths.items()}
        texts.update({k:normalize(r['text'])for k,r in outs.items()})
        for mode,text in texts.items():
            hit=text==gold
            a=summary[mode]
            a['questions']+=1
            a['exact']+=hit
            a['content']+=gold not in SHORT
            a['content_exact']+=hit and gold not in SHORT
            a['gain_vs_reader']+=hit and candidates[0]!=gold
            a['loss_vs_reader']+=not hit and candidates[0]==gold
            a['changed_vs_reader']+=text!=candidates[0]
            a['contains_reference']+=contains(gold.split(),text.split())
            a['longer']+=len(text.split())>len(gold.split())
            a['either_reader_exact']+=gold in candidates
            lengths[mode].append(len(text.split()))
            scores[mode].append(f1(text,gold))
        for s in range(len(shuffled)):
            v=(log[(j+s)%len(data)][2]>>j)&1
            shuffled[s].append((v,candidates[v]==gold,f1(candidates[v],gold)))
        if choice or reverse!=1:
            items.append(dict(index=j,question=ref['questions'][0],primary=pair[0],alternate=pair[1],
                 observation=outs['full']['text'],selected=choice,matched=[p,b],ref=answer))
    shifts=[(sum(a for a,b,c in group),sum(b for a,b,c in group),fsum(c for a,b,c in group)/len(group))for group in shuffled]
    for mode,a in summary.items():
        a['f1']=fsum(scores[mode])/len(data)
        a['median_words']=median(lengths[mode])
    for mode,v in get(QA/'results.json')['results'].items():
        assert summary[mode]['exact']==v['exact'] and summary[mode]['f1']==v['f1']
    for arm,name in [('full','full_reader'),('answer','answer_reader')]:
        sr=get(ARCHIVE)['scores'][arm]
        assert summary[name]['exact']==sr['exact']-sr['later_exact']
    assert shifts[0][1:]==(summary['witness']['exact'],summary['witness']['f1'])
    report={k:dict(minimum=min(v),median=median(v),maximum=max(v),at_least_intact=sum(x>=shifts[0][i] for x in v))
            for i,(k,v)in enumerate(zip(['alternate','exact','f1'],zip(*shifts[1:]),strict=True))}
    print('Mode: exact, F1, changed, gains, losses vs full reader, contains, median words')
    for k,v in summary.items():
        print(k,*(v[x]for x in ('exact','f1','changed_vs_reader','gain_vs_reader','loss_vs_reader','contains_reference','median_words')))
    print('Either',summary['witness']['either_reader_exact'],'intact',shifts[0],'other 499',report)
    save(OUT/'results.json',dict(source=sha(__file__),parent=sha(OUT/'sealed.json'),
         summary=summary,median_reference=median(lengths['reference']),shifts=shifts,controls=report,items=items))

if __name__=='__main__':
    assert __debug__
    score()
