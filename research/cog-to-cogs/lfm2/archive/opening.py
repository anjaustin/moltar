"""Is the distinction lost at sentence selection available in the learned
opening votes? Read the strongest word on each line with the identical frozen
checkpoint at the original state. Score the containing sentence only. This
compares scores across lines although training compared words within a line.
Keep every original decision, emitted word, prior and question unchanged.
"""
from collections import Counter
from pathlib import Path
import sys
import subprocess
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import D,HERE,B,SRC,get,save,sha,verify
sys.path.insert(0,str(D))
import align
from score_direct import evidence

def record(dst):
    seal=verify(HERE/'run')
    r=B/'direct-02'
    assert sha(r/'trained.json')==seal['corrected'] and sha(r/'cells/matched.json')==seal['cells']
    m=r/'train/full.model'
    assert sha(m)==get(r/'trained.json')['files']['full.model']
    tapes=[('time',HERE/'run/questions.tape',HERE/'run/train/full.bin'),
           ('contrast',HERE/'contrast/queries.tape',HERE/'contrast/train-full.bin'),
           ('coqa',r/'free/questions.tape',r/'free/full.bin')]
    assert sha(tapes[2][1])==get(r/'committed.json')['files']['questions.tape']
    dst.mkdir()
    save(dst/'inputs.json',dict(checkpoint=sha(m),tapes={n:sha(t)for n,t,y in tapes},
         programs={k:sha(HERE/k)for k in ('opening.cpp','opening.py')},prior={n:sha(y) for n,t,y in tapes}))
    for folder in ('train','cells'):
        exe=dst/f'open-{folder}'
        align.compile_source(B,B/'dialogue-02',HERE/'opening.cpp',exe,
            ('-Wno-return-type','-I',r/folder))
        for name,tape,orig in tapes:
            base=dst/(folder+'-'+name)
            subprocess.run([exe,m,tape,base.with_suffix('.bin'),base.with_suffix('.txt')],check=True)
            assert sha(base.with_suffix('.bin'))==sha(orig)
            if folder=='cells':
                assert sha(base.with_suffix('.txt'))==sha(dst/('train-'+name+'.txt'))
    save(dst/'records.json',{p.name:sha(p)for p in dst.iterdir()})

def score(dst):
    assert all(sha(dst/n)==v for n,v in get(dst/'records.json').items())
    def rows(n):
        return [tuple(map(int,s.split()))for s in (dst/f'cells-{n}.txt').read_text().splitlines()]
    data={}
    def count(tag,records):
        a=Counter()
        for (orig,idx,word),correct in records:
            a['n']+=1
            a['original']+=orig==correct
            a['opening']+=idx==correct
            a['different']+=orig!=idx
            a['gained']+=orig!=correct==idx
            a['lost']+=idx!=correct==orig
        data[tag]=dict(a)
    ts=rows('time')
    ds=get(HERE/'run/cases.json')
    for k,a,b in [('order',0,400),('repetition',400,1300)]:
        count(k,((z,next(i for i,d in enumerate(docs)if d.startswith('On ')))
              for z,(q,docs) in zip(ts[a:b],ds[a:b],strict=True) if len(docs)==2))
    xs=[x for x in map(json.loads,(SRC/'relations/turns.jsonl').read_bytes().splitlines())
        if x['kind']=='ordinary' and x['task'].startswith(('time_','route_'))]
    bypair={}
    for k,prefix in [('time','On '),('route','Bus ')]:
        checks=[]
        for x,z in zip(xs,rows('contrast'),strict=True):
            if not x['task'].startswith(k):
                continue
            target=next(i for i,d in enumerate(x['docs']) if d.startswith(prefix))
            checks.append((z,target))
            bypair.setdefault((x['cell'],x['task'][-1]),[]).append(z[1]==target)
        count(k,checks)
    assert len(bypair)==384 and all(len(v)==2 for v in bypair.values())
    data['both_opening']=sum(map(all,bypair.values()))
    targets=[y for d in align.build.dataset(B,'validation')for y in evidence(d)]
    count('coqa',((x,y)for x,y in zip(rows('coqa'),targets,strict=True)if y is not None))
    assert data['coqa']['original']==3812
    save(dst/'results.json',dict(records=sha(dst/'records.json'),scores=data))
    print(data)

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    p=Path(sys.argv[1]).resolve()
    record(p)
    score(p)
