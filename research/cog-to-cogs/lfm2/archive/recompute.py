"""Reproduce greedy winners at changed prefixes without the memo table.

Ask the frozen CPU independently of the routing script. Replay every new
prompt and prefix in lexicographic order. Also verify the full main and
focused trajectories of each panel's first example in every condition.
"""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import GEN,HERE,sha,save,get,verify
from check import readlines,P

def run(lab,out):
    meta=verify(HERE/'run')
    assert sha(lab/GEN)==meta['models'][GEN] and all(sha(lab/'native-build/bin'/n)==a for n,a in meta['libs'].items())
    assert all(sha(P/k)==v for k,v in get(P/'sealed.json')['files'].items())
    cases={(name,j):(p,opts)for name,j,p,opts,_,_ in get(P/'inputs.json')}
    todo={}
    def include(prompt,prefix,w):
        assert todo.setdefault((tuple(prompt),tuple(prefix)),w)==w
    for prompt,prefix,w in readlines(P/'steps.jsonl'):
        include(prompt,prefix,w)
    n=len(todo)
    checks=set()
    for name,i,mode,pick,trace in readlines(P/'responses.jsonl'):
        p,views=cases[name,i]
        key=(name,len(p),mode)
        if key in checks:
            continue
        checks.add(key)
        prefix=[]
        for a,b,_,_,y in trace:
            include(p,prefix,a)
            if mode!='separate':
                include(views[pick],prefix,b)
            prefix.append(y)
    out.mkdir()
    requests=sorted(todo)
    save(out/'inputs.json',dict(code=sha(__file__),receipt=sha(P/'sealed.json'),prefixes=requests))
    data=''.join(' '.join(map(str,[len(p),len(seq),*p,*seq]))+'\n' for p,seq in requests)
    with (out/'raw').open('xb') as fp,(out/'log').open('xb') as log:
        subprocess.run([HERE/'step',lab/GEN],input=data.encode(),stdout=fp,stderr=log,
                       check=True,env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0'))
    counter=Counter()
    for x,row in zip(requests,(out/'raw').read_text().splitlines(),strict=True):
        w,e,ext=map(int,row.split())
        assert w==todo[x] and e==(w==7)
        counter['extended' if ext else 'restarted']+=1
    save(out/'checked.json',dict(files={k.name:sha(k)for k in out.iterdir()},
                                total=len(todo),novel=n,controls=len(checks),calls=counter))
    print('Recomputed',len(todo),'including all',n,'previously unseen states;',counter,sha(out/'checked.json'))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    run(*[Path(x).resolve()for x in sys.argv[1:]])
