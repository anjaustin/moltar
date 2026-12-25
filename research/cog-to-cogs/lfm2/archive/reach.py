"""Can this specific circuit repair a literal reference on CoQA at all?

RAW: Original 500 validation stories, all 7,983 unedited human answers,
one intact document per story. Existing frozen all-sentence addresses.
Use LFM2's tokenizer, no implicit space or tag. Read the answers only in
the auditor. No generation and no use of validation to change the rule.

NODES: A necessary condition for repairing the first wrong token on a
trajectory to the canonical ID sequence is that the switch could emit
the required ID at that point in place of some different greedy proposal.
Until that first difference it has seen only the reference prefix, and
each earlier greedy ID has equaled the required one. Hence its state up
to that step is fully determined. Enumerate all alternate successors at
eligible reads. If the rule would overwrite a correct proposal, stop:
the alternate candidates are all mapped to the same non-reference ID.
EOG is always the model's decision. No first token has a previous ID.

REFLECT: Count potentially repairable sequences, correct reference paths
that would be disturbed, and the consequences of stopping the read after
the first match. Use the same calculation on the sealed altered outputs
where the actual original mistake and its replacement are known.

SYNTHESIZE: This is a necessary-condition count for one exact tokenization
of one reference, assuming only one source and unconditional permission.
It cannot predict the model's actual outputs, normalized accuracy,
alternate valid phrasings, clarification rate or the effect of retrieval.
"""
from collections import defaultdict,Counter
from pathlib import Path
import re
import struct
import sys
import json
import subprocess as sp
sys.path.insert(0,str(Path(__file__).resolve().parent))
import why as w
from score_direct import normalize,SHORT
for mod in ('audit','run'):sys.modules.pop(mod,None)
from judge import vocab
from capture import GEN,verify
import os
LAB=Path(os.environ['TMPDIR']).resolve()/'opencode/state-e2e.1cw7fkac'
P=w.HERE/'reference-01'
OP=w.HERE/'opening'

def texts(rows):
    for story in rows:
        yield story['story']
        yield from story['answers']['input_text']

def run():
    base=verify(w.HERE/'run')
    assert w.sha(LAB/GEN)==base['models'][GEN]
    assert all(w.sha(LAB/'native-build/bin'/n)==h for n,h in base['libs'].items())
    rows=w.A.build.dataset(w.B,'validation')
    P.mkdir()
    r=w.SRC.parent
    lib=LAB/'native-build/bin'
    cmd=['clang','-std=gnu11','-O3','-Wall','-Wextra','-Werror','-UNDEBUG',
         *['-I'+str(i)for i in [r/'memory',r/'llama.cpp/include',r/'llama.cpp/ggml/include']],
         w.HERE/'units.c','-L',lib,'-lllama','-lggml','-lggml-base','-lggml-cpu','-lm',
         '-Wl,-rpath,'+str(lib),'-o',P/'units']
    sp.run(cmd,check=True)
    with (P/'strings').open('xb')as f:
        for s in texts(rows):
            data=s.encode()
            f.write(struct.pack('<I',len(data))+data)
    w.save(P/'freeze.json',dict(opening=w.sha(OP/'records.json'),dataset=w.A.build.FILES['validation'],
         sources={str(x):w.sha(x) for x in (Path(__file__),w.HERE/'units.c',r/'memory/prompt_builder.h',
                                              w.HERE/'pieces.txt',P/'units',P/'strings')},cmd=list(map(str,cmd))))
    with (P/'strings').open('rb')as f,(P/'ids').open('xb')as out,(P/'err').open('xb')as err:
        sp.run([P/'units',LAB/GEN],stdin=f,stdout=out,stderr=err,check=True)
    w.save(P/'sealed.json',{k.name:w.sha(k)for k in P.iterdir()})

def possible(doc,chosen,ids):
    pool=None
    opportunities=[]
    hit=None
    forced=None
    for j in range(1,len(ids)):
        if pool is None:
            options={k+1 for k,v in enumerate(doc[:-1])if v==ids[j-1]}
        else:
            options=pool
        values={doc[k]for k in options}
        candidate=chosen in options and len(options)>1
        if candidate and doc[chosen]==ids[j] and len(values)>1:
            opportunities.append(j)
        if candidate and ids[j]in values:
            if hit is None:hit=j
            if doc[chosen]!=ids[j]:
                forced=j
                break
            selected={k for k in options if doc[k]==ids[j]}
            if len(selected)<2:break
            chosen+=1
            pool={k+1 for k in selected if k+1<len(doc)}
        elif pool is not None:
            break
    return opportunities,hit,forced

def audit():
    assert all(w.sha(P/k)==h for k,h in w.get(P/'sealed.json').items())
    meta=w.get(P/'freeze.json')
    assert all(w.sha(k)==v for k,v in meta['sources'].items())
    assert meta['opening']==w.sha(OP/'records.json') and all(w.sha(OP/k)==v for k,v in w.get(OP/'records.json').items())
    f=w.HERE/'follow'
    assert w.get(f/'results.json')['graded']==w.sha(f/'graded.json')
    validated=0
    for (tag,i,p,doc,choice,enabled),(a,b,arms)in zip(w.get(f/'inputs.json'),w.get(f/'graded.json'),strict=True):
        assert tag==a and i==b
        r=arms['follow']
        if r['changes']:
            ((k,g,y),)=r['changes']
            ok,hit,forced=possible(doc,choice,r['ids'][:-1])
            assert enabled and k in ok and forced is None and hit==r['hits'][0] and y==r['ids'][k]
            assert possible(doc,choice,arms['full']['ids'][:-1])[2]==k
            validated+=1
    table=vocab()
    turns=iter((OP/'cells-coqa.txt').read_text().splitlines())
    ids=iter(map(json.loads,(P/'ids').read_bytes().splitlines()))
    def fetch(text):
        seq=next(ids)
        assert b''.join(table[k][1]for k in seq)==text.encode()
        return seq
    scores=defaultdict(Counter)
    rows=w.A.build.dataset(w.B,'validation')
    for row in rows:
        raw=row['story']
        doc=fetch(raw)
        mem=w.A.Evidence(raw)
        orig=list(re.finditer(r'\w+|[^\w\s]',raw))
        assert [h[0].lower()for h in orig]==[x for line in mem.lines for x in line]
        token_index=[k for k,v in enumerate(doc)for _ in table[v][1]]
        for j,(q,ref)in enumerate(zip(row['questions'],row['answers']['input_text'],strict=True)):
            _,s,u=map(int,next(turns).split())
            start=orig[sum(map(len,mem.lines[:s]))+u].start()
            choice=token_index[len(raw[:start].encode())]
            target=fetch(ref)
            opts,hit,forced=possible(doc,choice,target)
            labels=['all','content' if normalize(ref)not in SHORT else 'short','first' if not j else 'later']
            if w.A.build.tokens(q)[:2]==['what','time']:labels+=['what_time']
            for label in labels:
                c=scores[label]
                c['n']+=1
                c['fewer_than_two_tokens']+=len(target)<2
                c['hit']+=hit is not None
                c['alternate_can_be_repaired']+=bool(opts)
                c['only_after_opening']+=bool(opts and min(opts)>hit)
                c['would_override_reference']+=forced is not None
                c['positions_that_could_be_repaired']+=len(opts)
    assert next(ids,None)is next(turns,None)is None and scores['all']['n']==7983
    print('Known switches verified',validated,dict(scores))
    w.save(P/'counts.json',dict(records=w.sha(P/'sealed.json'),code=w.sha(__file__),validated=validated,counts=scores))

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='run':run()
    if sys.argv[1]=='check':audit()
