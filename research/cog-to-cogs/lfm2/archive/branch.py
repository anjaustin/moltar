"""Exposed study 19 diagnostic, separate from original captures and tests.

RAW. Use all named time and destination queries in the ordinary cells. Reuse
the original, byte-checked full turns; decode each distinct single-document
action once with focus.c. Re-run one original for every question form in each
of these new batches as a runtime control. No prefix or limit on responses.
NODES. Compare the original two sources, CoQA, independent native MaxSim,
and a switch circuit that maximizes the sum across two different sources.
Also check native MaxSim on just the actual question rows. No training.
REFLECT. All six pairs of the four original questions per cell. Break out
same-bus opposite requests, other-bus opposite requests and same requests
for different buses. The last group challenges the exclusion assumption.
SYNTHESIZE. Count passage choices, whole answers on the original evidence
and both answers right. Reuse original literal grading and grade unrecognized
answers in a separate hash-ordered review, with no method or scores attached.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import B, HERE, GEN, SRC, sha, get, save, verify
sys.path.insert(0,str(SRC/'relations'))
import design

def plan():
    f=HERE/'contrast'
    assert sha(f/'sealed.json')=='e724cf5c6b6cedaea94edae7439f3eff1bb539f48e52dab0b1d1bab56ee29710'
    assert all(sha(f/k)==v for k,v in get(f/'sealed.json').items())
    s=SRC/'relations'
    old=B/'relations'
    assert sha(s/'turns.jsonl')==sha(old/'turns.jsonl')==get(f/'inputs.json')['source']['turns.jsonl']
    assert all(sha(old/k)==v for k,v in get(old/'review.lock')['hashes'].items())
    raw=get(old/'observations.json')
    xs=[r for r in map(json.loads,(s/'turns.jsonl').read_bytes().splitlines())
        if r['kind']=='ordinary' and r['task'].startswith(('time_', 'route_'))]
    assert len(xs)==768
    for r in xs:
        k=f"raw/{r['i']}.json"
        assert sha(old/k)==raw[k]
        a,b=get(old/k)
        for field in ('prompt','ids','draft_hex','stop','snapshot'):
            assert a[field]==b[field]
        assert r['answer'].encode().hex()==a['draft_hex'] and a['ids'][-1]==7 and a['stop']
    singles=sorted({(r['question'],d) for r in xs for d in r['docs']})
    assert len(singles)==112
    blocks=[]
    for j in range(0,len(singles),16):
        block=[[q,d,''] for q,d in singles[j:j+16]]
        for q in sorted({r['question'] for r in xs}):
            block.append([q,*[r['docs'] for r in xs if r['question']==q][j//16]])
        blocks.append(block)
    return xs,blocks

def run(lab,dst):
    v=verify(HERE/'run')
    assert sha(lab/GEN)==v['models'][GEN]
    assert all(sha(lab/'native-build/bin'/n)==h for n,h in v['libs'].items())
    xs,blocks=plan()
    old={(r['question'],*r['docs']):r['i'] for r in xs}
    dst.mkdir()
    save(dst/'plan.json',dict(input=sha(HERE/'contrast/sealed.json'),initial=sha(HERE/'run/freeze.json'),
        code=sha(__file__),design=sha(SRC/'relations/design.py'),original=sha(B/'relations/review.lock'),blocks=blocks))
    env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')
    with (dst/'log').open('xb') as log:
        for i,block in enumerate(blocks):
            p=dst/f'{i}.jsonl'
            data=str(len(block))+'\n'+''.join('\n'.join(k)+'\n' for k in block)
            with p.open('xb') as out:
                subprocess.run([HERE/'focus',lab/GEN],input=data.encode(),stdout=out,stderr=log,check=True,env=env)
            for spec,(_,_,_,prompt,ids,text) in zip(block,map(json.loads,p.read_bytes().splitlines()),strict=True):
                assert ids[-1]==7 and not set(ids[:-1])&{2,7}
                if spec[-1]:
                    r=get(B/'relations/raw'/f'{old[tuple(spec)]}.json')[0]
                    assert (prompt,ids,text)==(r['prompt'],r['ids'],r['draft_hex'])
    assert plan()==(xs,blocks)
    save(dst/'sealed.json',{p.name:sha(p) for p in dst.iterdir()})
    print('Natural single-source actions 112; exact full prompt/token/EOG controls 28',sha(dst/'sealed.json'))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    run(*[Path(x).resolve() for x in sys.argv[1:]])
