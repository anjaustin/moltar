"""Recompute both forecasts on every altered prefix in a separate order.

For each unique (prompt, altered prefix), include all ancestors back to the
original complete prompt. Reuse only exact shared prefixes within this replay.
Greedy winners are recorded even where the selected output differed.
"""
from collections import Counter
from pathlib import Path
import json
import sys
import subprocess
import os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from together import data,get,sha,save,HERE,GEN,verify

def run(lab,out,results):
    meta=verify(HERE/'run')
    assert sha(lab/GEN)==meta['models'][GEN]
    assert all(sha(lab/'native-build/bin'/n)==h for n,h in meta['libs'].items())
    _,natural=data()
    todo={}
    sources={}
    for p in results:
        assert all(sha(p/k)==h for k,h in get(p/'sealed.json')['files'].items())
        sources[p.name]=sha(p/'sealed.json')
        for line in (p/'steps.jsonl').read_bytes().splitlines():
            prompt,seq,w=json.loads(line)
            query=tuple(prompt),tuple(seq)
            assert todo.setdefault(query,w)==w
    novel=len(todo)
    for (p,s) in list(todo):
        for j in range(len(s)):
            k=p,s[:j]
            if natural[p][:j]==s[:j]:
                assert todo.setdefault(k,natural[p][j])==natural[p][j]
            else:assert k in todo
    out.mkdir()
    keys=sorted(todo)
    with (out/'requests').open('x') as f:
        for p,s in keys:
            print(len(p),len(s),*p,*s,file=f)
    save(out/'inputs.json',dict(program=sha(__file__),engine=sha(HERE/'step'),sources=sources,
          root=sha(HERE/'run/freeze.json'),requests=sha(out/'requests'),novel=novel,total=len(keys)))
    with (out/'requests').open('rb') as f,(out/'raw').open('xb') as raw,(out/'log').open('xb') as log:
        subprocess.run([HERE/'step',lab/GEN],stdin=f,stdout=raw,stderr=log,check=True,
                       env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0'))
    c=Counter()
    for key,line in zip(keys,(out/'raw').read_text().splitlines(),strict=True):
        w,e,ext=map(int,line.split())
        assert w==todo[key] and (w==7)==bool(e)
        c['extend' if ext else 'prefill']+=1
    save(out/'verified.json',dict(counts=c,files={k.name:sha(k)for k in out.iterdir()}))
    print('Recomputed',novel,'novel states and',len(todo)-novel,'ordinary controls',c,sha(out/'verified.json'))

if __name__=='__main__':
    assert __debug__
    lab,dst,*results=[Path(s).resolve()for s in sys.argv[1:]]
    assert results
    run(lab,dst,results)
