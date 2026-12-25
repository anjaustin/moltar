"""Recover the MaxSim arm after evidence_pairs declined the first time question.

Use the ordinary native index/query path without the restricted quantity
features. The retriever scores each query-document pair independently.
Write all documents and queries verbatim in a new directory. Compare scores
only inside each original candidate list. Keep the failed capture.
"""
import os
import sys
from pathlib import Path
import subprocess
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import COL, HERE, sha, save, verify

def record(out,lab):
    v=verify(out)
    dest=out/'native'
    dest.mkdir()
    model=lab/COL
    exe=HERE/'moltar_rag_native'
    assert sha(model)==v['models'][COL]
    assert all(sha(lab/'native-build/bin'/n)==h for n,h in v['libs'].items())
    files=[Path(__file__),exe,*(out/'colbert').iterdir()]
    init=dict(freeze=sha(out/'freeze.json'),recovery={p.name:sha(p) for p in files})
    save(dest/'inputs.json',init)
    pairs=[s.split('\t') for s in (out/'pairs.tsv').read_text().splitlines()]
    questions=sorted(set(q for q,d in pairs))
    docs=sorted(set(d for q,d in pairs))
    env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')
    idx=dest/'index'
    with (dest/'log').open('xb') as log:
        for action,items in [('ingest',docs),('query',questions)]:
            for i,text in enumerate(items):
                p=dest/f'{action}-{i}'
                with p.open('xb') as f:
                    f.write(text.encode())
                cmd=[exe,action,p,idx,'native',model]
                if action=='query':
                    cmd.append(str(len(docs)))
                with p.with_suffix('.out').open('xb') as f:
                    subprocess.run(cmd,check=True,stdout=f,stderr=log,env=env)
                if action=='ingest':
                    assert (idx/f'chunk_{i}.txt').read_bytes()==text.encode()
                else:
                    values=[list(map(int,x.split('|')))for x in p.with_suffix('.out').read_text().splitlines()]
                    assert [n for n,v,k in values]==list(range(1,len(docs)+1))
                    assert sorted(k for n,v,k in values)==list(range(len(docs)))
                    assert sorted(values,key=lambda a:(-a[1],a[2]))==values
    assert verify(out)==v and init['recovery']=={p.name:sha(p) for p in files}
    save(out/'native.json',dict(freeze=init['freeze'],files={
        str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()}))
    print('native MaxSim',len(docs),'documents',len(questions),'questions',sha(out/'native.json'))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    record(*[Path(s).resolve() for s in sys.argv[1:]])
