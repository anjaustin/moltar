"""Follow-up on the existing study 19 panel. This is a source-choice diagnostic.

For each of the 192 ordinary two-record setups and each named bus, the time
and destination questions need opposite records. Compare independent reads
with the same questions and facts. For the CoQA reader, compare the actual
multisets of active features after subtracting the two alternatives. For
MaxSim, check the number of pairs where the time question favors the schedule
more strongly than the destination question does. The latter comparison uses
both questions; it cannot choose a source for a single prompt by itself.
"""
import os
from collections import Counter,defaultdict
from pathlib import Path
import subprocess
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import B, D, HERE, SRC, COL, verify, get, save, sha
S=SRC/'relations'
sys.path[:0]=[str(D),str(S)]
import design
import attention as A

def inputs(out,lab,dest):
    v=verify(out)
    r=B/'direct-02'
    assert sha(r/'trained.json')==v['corrected'] and sha(r/'cells/matched.json')==v['cells']
    for parent,receipt in (('train','trained.json'),('cells','cells/matched.json')):
        assert sha(r/parent/'reader')==get(r/receipt)['files']['reader']
    assert all(sha(r/'train'/(arm+'.model'))==get(r/'trained.json')['files'][arm+'.model'] for arm in ('full','answer'))
    assert sha(lab/COL)==v['models'][COL]
    assert all(sha(lab/'native-build/bin'/n)==h for n,h in v['libs'].items())
    assert sha(HERE/'moltar_rag_native')==get(out/'native/inputs.json')['recovery']['moltar_rag_native']
    data=[json.loads(s) for s in (S/'turns.jsonl').read_bytes().splitlines()]
    for row,x in zip(data,design.plan(),strict=True):
        assert all(row[k]==val for k,val in x.items())
        assert design.digest(dict(question=row['question'],passages=row['docs'],answer=row['answer'],mark=None))==row['key']
    rows=[row for row in data if row['kind']=='ordinary' and row['task'].startswith(('time_','route_'))]
    assert len(data)==1600 and len(rows)==768
    qs=sorted(set(x['question'] for x in rows))
    ds=sorted(set(d for x in rows for d in x['docs']))
    assert len(qs)==4 and len(ds)==28
    dest.mkdir()
    with (dest/'queries.tape').open('xb') as f:
        w=A.build
        w.write(f,[len(rows)])
        for x in rows:
            w.send(f,w.tokens('\n'.join(x['docs'])))
            w.write(f,[1])
            w.send(f,w.tokens(x['question']))
            w.write(f,[0])
    save(dest/'inputs.json',dict(freeze=sha(out/'freeze.json'),tape=sha(dest/'queries.tape'),questions=qs,documents=ds,
         source={k.name:sha(k)for k in [S/'turns.jsonl',S/'design.py',D/'attention.py',Path(__file__)]}))
    for exe in ('train','cells'):
        for arm in ('full','answer'):
            subprocess.run([r/exe/'reader','free',dest/'queries.tape',dest/(exe+'-'+arm),arm,r/'train'/(arm+'.model')],check=True)
    for arm in ('full','answer'):
        assert sha(dest/('train-'+arm+'.bin'))==sha(dest/('cells-'+arm+'.bin'))
    env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')
    idx=dest/'index'
    with (dest/'log').open('xb') as log:
        for kind,items in [('ingest',ds),('query',qs)]:
            for i,text in enumerate(items):
                p=dest/f'{kind}-{i}'
                with p.open('xb') as f:
                    f.write(text.encode())
                with p.with_suffix('.out').open('xb') as f:
                    command=[HERE/'moltar_rag_native',kind,p,idx,'native',lab/COL]
                    subprocess.run(command+([str(len(ds))]if kind=='query' else []),stdout=f,stderr=log,check=True,env=env)
                if kind=='ingest':
                    assert (idx/f'chunk_{i}.txt').read_text()==text
    save(dest/'sealed.json',{str(p.relative_to(dest)):sha(p)for p in dest.rglob('*')if p.is_file()})
    return rows

def tally(dest,rows):
    assert all(sha(dest/file)==v for file,v in get(dest/'sealed.json').items())
    args=get(dest/'inputs.json')
    ds=args['documents']
    scores={}
    for i,q in enumerate(args['questions']):
        raw=[list(map(int,s.split('|')))for s in (dest/f'query-{i}.out').read_text().splitlines()]
        assert len(raw)==len(ds) and sorted(z[2]for z in raw)==list(range(len(ds)))
        for _,value,index in raw:
            scores[q,ds[index]]=value
    counts=Counter()
    margins=defaultdict(dict)
    choices=defaultdict(dict)
    diff={}
    unshared=Counter()
    for arm in ('full','answer'):
        words,_,_,_,w=A.checkpoint(B/'direct-02/train'/(arm+'.model'))
        ids={word:i for i,word in enumerate(words)}
        for x,(j,*_) in zip(rows,A.replies(dest/('train-'+arm+'.bin')),strict=True):
            q=A.build.tokens(x['question'])
            mem=A.Evidence('\n'.join(x['docs']))
            assert len(mem.lines)==2
            lex,_=mem.prompt(q)
            options=list(A.candidates(mem,q,0,A.ABSENT,lex,ids))
            assert A.choose(options,w)==j
            key=(x['cell'],x['task'][-1])
            task=x['task'].split('_')[0]
            table=next(i for i,d in enumerate(x['docs']) if d.startswith('On '))
            other=1-table
            f=[Counter(opt)for opt in options]
            delta=f[table].copy()
            delta.subtract(f[other])
            raw=[scores[x['question'],d]for d in x['docs']]
            chosen=raw.index(max(raw))
            diff[key,task]=f,{k:n for k,n in delta.items() if n}
            margins[key][task]=raw[table]-raw[other]
            choices[key][task,arm]=j==table
            choices[key][task,'colbert']=chosen==table
            choices[key][task,'lexical']=lex==table
    for key in choices:
        a,da=diff[key,'time']
        b,db=diff[key,'route']
        counts['identical_contrasts']+=da==db
        fields={k[0]for u,v in zip(a,b)for k in set(u)|set(v) if u[k]!=v[k]}
        unshared[str(sorted(fields))]+=1
        for name in ('full','answer','colbert','lexical'):
            t=choices[key]['time',name]
            d=not choices[key]['route',name]
            counts[name+'_both']+=t and d
            counts[name+'_time']+=t
            counts[name+'_destination']+=d
            counts[name+'_neither']+=not t and not d
        m=margins[key]
        counts['margin_right_direction']+=m['time']>m['route']
        counts['margin_equal']+=m['time']==m['route']
        counts['zero_scores_difference']+=int(m['time']==0)+int(m['route']==0)
    assert len(choices)==384
    data=dict(ledger=sha(dest/'sealed.json'),pairs=len(choices),counts=dict(counts),fields_different=dict(unshared))
    save(dest/'results.json',data)
    print(data)

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    out,lab,dest=[Path(x).resolve() for x in sys.argv[1:]]
    tally(dest,inputs(out,lab,dest))
