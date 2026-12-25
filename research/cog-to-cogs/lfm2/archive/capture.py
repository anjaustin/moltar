"""Frozen-transfer diagnostic. Run at the Moltar root; use a new output folder.

RAW: all 400 focus and 900 repetition entries, excluding their duplicated
instrument controls. The cases and previous natural scores are familiar.
NODES: Use only the frozen CoQA reader's sentence choice on each unaltered
story and question, with no preceding turns. Hand one intact source to the
pinned generator. Score against the original question on the original facts.
REFLECT: Controls are full context, first, last, lexical, answer-only CoQA,
ColBERT MaxSim, and one source on full/MaxSim agreement (both otherwise).
Ties go to the earlier record. Timetable only is a diagnostic reference.
SYNTHESIZE: Grade separately on both two-source panels, including gains,
losses, source choice, and both sides of a swap. Compare the single-source
controls separately. All original generations must match the published host
records. Decode every unique (question, sources) once to natural EOG. The
reader and retriever receive no labels. No training or changes to tests.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd()
B = ROOT / 'build/cog-to-cogs'
SRC = ROOT / 'research/cog-to-cogs'
D = SRC / 'integration/dialogue/direct'
P = SRC / 'binding'
HERE = Path(__file__).resolve().parent
GEN = 'LFM2-350M-Q4_0.gguf'
COL = 'LFM2-ColBERT-350M-Q4_0.gguf'
WEIGHTS = {GEN: '8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796',
           COL: '82e64c8fbd047a5ac7187be5f7d11bddc122c190a7bfcbd8bbfece42bc8fa5e7'}
LOCKS = {'focus': 'e33f9d15cb5a2e053a5035902bc5c291058acc404430bf0be2e880e9889d5c11',
         'repetition': '13fc3ce2092b6e8d893cc083738a7a45f04d71c92552a625f8bc0e9e00e05cca'}
ARMS = ('full','answer','lexical')

def sha(x):
    with Path(x).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(p,x):
    with p.open('x') as f:
        json.dump(x,f,indent=2,sort_keys=True)
        f.write('\n')

def get(p):
    return json.loads(p.read_bytes())

def sources():
    for panel,n in [('focus',400),('repetition',900)]:
        path = B/('binding-'+panel)
        assert sha(path/'records.lock') == LOCKS[panel]
        for file,code in get(path/'records.lock').items():
            assert sha(path/file)==code
        meta = get(path/'freeze.json')
        for file,code in meta['source'].items():
            assert sha(P/file)==code
        for row in meta['examples'][:n]:
            yield row['question'],tuple(row['docs'])

def ledger():
    cases = list(sources())
    singles = sorted(set((q,d) for q,docs in cases for d in docs))
    prompts = list(dict.fromkeys(cases + [(q,(d,)) for q,d in singles]))
    assert (len(cases),len(singles),len(prompts)) == (1300,300,1400)
    return cases,singles,prompts

def pack(out,lab):
    sys.path.insert(0,str(D/'minimum'))
    import prefix
    r = B/'direct-02'
    receipt = prefix.lock(B,B/'dialogue-02',r)
    check = get(r/'cells/matched.json')
    assert check['commitments']==sha(r/'committed.json')
    assert check['trained']==sha(r/'trained.json')
    assert all(sha(r/'cells'/k)==h for k,h in check['files'].items())
    assert all(sha(lab/k)==h for k,h in WEIGHTS.items())
    cases,singles,prompts = ledger()
    out.mkdir()
    save(out/'cases.json',cases)
    save(out/'prompts.json',prompts)
    with (out/'questions.tape').open('xb') as f:
        w = prefix.build
        w.write(f,[len(cases)])
        for q,docs in cases:
            w.send(f,w.tokens('\n'.join(docs)))
            w.write(f,[1])
            w.send(f,w.tokens(q))
            w.write(f,[0])
    with (out/'pairs.tsv').open('x') as f:
        for q,d in singles:
            f.write(q+'\t'+d+'\n')
    files = {p.name:sha(p) for p in out.iterdir()}
    programs = {name:sha(HERE/name) for name in ('focus','pairs','capture.py')}
    libs = {p.name:sha(p) for p in (lab/'native-build/bin').glob('*.0.dylib')}
    save(out/'freeze.json',dict(inputs=files,models=WEIGHTS,old=LOCKS,coqa=receipt,libs=libs,
         corrected=sha(r/'trained.json'),cells=sha(r/'cells/matched.json'),programs=programs,
         submodule=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'research/llama.cpp',text=True).strip()))
    print('freeze',sha(out/'freeze.json'),len(cases),len(singles),len(prompts))

def verify(out):
    v=get(out/'freeze.json')
    assert all(sha(out/n)==h for n,h in v['inputs'].items())
    assert all(sha(HERE/n)==h for n,h in v['programs'].items())
    return v

def run(kind,out,lab):
    v=verify(out)
    dest=out/kind
    dest.mkdir()
    env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')
    if kind in ('train','cells'):
        r=B/'direct-02'
        assert sha(r/'trained.json')==v['corrected'] and sha(r/'cells/matched.json')==v['cells']
        check=get(r/('trained.json' if kind=='train' else 'cells/matched.json'))
        exe=r/kind/'reader'
        assert sha(exe)==check['files']['reader']
        for name in ARMS:
            model=('answer' if name=='answer' else 'full')+'.model'
            assert sha(r/'train'/model)==get(r/'trained.json')['files'][model]
            subprocess.run([exe,'free',out/'questions.tape',dest/name,name,r/'train'/model],check=True)
    else:
        assert kind in ('colbert','lfm')
        assert all(sha(lab/'native-build/bin'/n)==h for n,h in v['libs'].items())
        model=lab/(COL if kind=='colbert' else GEN)
        assert sha(model)==v['models'][model.name]
        with (dest/'log').open('xb') as log:
            if kind=='colbert':
                with (dest/'scores.tsv').open('xb') as f:
                    subprocess.run([HERE/'pairs',model],input=(out/'pairs.tsv').read_bytes(),
                                   env=env,stdout=f,stderr=log,check=True)
            else:
                cases=get(out/'prompts.json')
                for j in range(0,len(cases),20):
                    batch=cases[j:j+20]
                    text=str(len(batch))+'\n'+''.join(q+'\n'+docs[0]+'\n'+
                        (docs[1] if len(docs)==2 else '')+'\n' for q,docs in batch)
                    with (dest/f'{j:04}.jsonl').open('xb') as f:
                        subprocess.run([HERE/'focus',model],input=text.encode(),env=env,
                                       stdout=f,stderr=log,check=True)
                    rows=[json.loads(x) for x in (dest/f'{j:04}.jsonl').read_bytes().splitlines()]
                    assert len(rows)==len(batch)
                    assert all(row[4][-1]==7 and not set(row[4][:-1])&{2,7} for row in rows)
    assert v==verify(out)
    save(out/(kind+'.json'),dict(freeze=sha(out/'freeze.json'),files={p.name:sha(p) for p in dest.iterdir()}))
    print(kind,sha(out/(kind+'.json')))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    mode=sys.argv[1]
    out,lab=map(lambda s: Path(s).resolve(),sys.argv[2:])
    if mode=='pack':
        pack(out,lab)
    else:
        run(mode,out,lab)
