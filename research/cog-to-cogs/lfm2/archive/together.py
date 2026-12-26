"""Development experiment after seeing all single-source and ordinary results.

RAW. Preserve both source texts in the main context of frozen LFM2. Open
a separate context for the source chosen by frozen ColBERT in the original
two-item list. Every token position has two greedy forecasts at the same
generated prefix. The membership memory holds only external document IDs.

NODES. Only when both forecasts occur in the selected document and neither
occurs in the other may the focused path decide. In all other cases the full
context decides, including EOG. Membership is token ID equality; punctuation
and word fragments have the same rights as every other ID. No clock/name
parser or labels. Supplied circuit, no fit. Generated IDs advance both private
contexts. The membership set itself is static for the turn.

REFLECT. Invert retrieval. Also disconnect the chosen prefix from the focused
read: use that context's own free run at the same step, EOG after completion.
Unswitched full and focused-only are sealed controls. Test all 1100 original
two-source prompts plus all 768 ordinary named lookups of study 19. Single
source controls have no competition and are unchanged by construction.

SYNTHESIZE. Score whole replies, gains, losses, both sides and source swaps;
preserve even a correct number inside a wrong assertion as a failed reply.
Every (prompt IDs, generated prefix) with a previously recorded greedy winner
uses that exact winner. Ask the pinned CPU for every other state, including
after any intervention; do not splice or repair an answer. Check live replays
of the first full and both individual runs of every panel and question form.
"""
import json
import os
import sys
import subprocess
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import B, GEN, HERE, SRC, get, save, sha, verify
from judge import decode, plan, vocab
from switch import signals
from pulse import Circuit,bits,number

def circuit():
    # Full and focused forecasts. Each has presence bits at the two addresses
    # read from unchanged source postings. Direct output is an emitted token.
    c=Circuit(36)
    g,m=c.pins[:16],c.pins[16:32]
    a,b,d,e=c.pins[32:]
    take=c.AND(c.AND(a,d),c.NOT(c.XOR(c.XOR(b,e),c.AND(b,e))))
    c.outputs=(*c.select(take,m,g),take)
    return c

def source_switch():
    c=Circuit(53)
    c.outputs=(c.XOR(c.greater(c.pins[26:52],c.pins[:26]),c.pins[52]),)
    return c

def data():
    p=HERE/'run'
    f=HERE/'branch'
    assert sha(p/'lfm.json')=='7abb8d766e7e04e32d280d261de5f256c2334ba6f478c796332b5581c3e29031'
    assert sha(f/'sealed.json')=='438c7c92acb4c2ebede97d4e903e09c248a56cc21f0bb8be79d6463bc53108a1'
    assert all(sha(p/'lfm'/n)==v for n,v in get(p/'lfm.json')['files'].items())
    assert all(sha(f/n)==v for n,v in get(f/'sealed.json').items())
    native=signals()
    table=vocab()
    def text(seq):
        return b''.join(table[i][1]for i in seq).decode()
    cache={}
    docs={}
    by_name={}
    inputs=[]
    def add(q,ds,rec):
        decode(table,q,ds,rec)
        prompt=tuple(rec[-3])
        ids=tuple(rec[-2])
        assert by_name.setdefault((q,*ds),prompt)==prompt
        assert cache.setdefault(prompt,ids)==ids
        lines=[[]]
        # Recover passage token boundaries by matching the full printed
        # context prefix and the exact external bytes in order.
        start=next(i for i in range(len(prompt)) if text(prompt[1:i]).endswith('\nContext:\n'))
        for doc in ds:
            end=next(i for i in range(start+1,len(prompt)) if text(prompt[start:i])==doc)
            assert docs.setdefault(doc,prompt[start:end])==prompt[start:end]
            assert text([prompt[end]])=='\n'
            start=end+1
    stream=(json.loads(v) for qfile in sorted((p/'lfm').glob('*.jsonl'))for v in qfile.read_bytes().splitlines())
    for i,((q,ds),rec) in enumerate(zip(get(p/'prompts.json'),stream,strict=True)):
        add(q,ds,rec)
        if len(ds)==2:
            inputs.append(('order' if i<400 else 'repetition',i,q,ds))
    xs,blocks=plan()
    for i,block in enumerate(blocks):
        stream=(json.loads(v)for v in (f/f'{i}.jsonl').read_bytes().splitlines())
        for (q,a,b),rec in zip(block,stream,strict=True):
            add(q,[a,b]if b else [a],rec)
    for x in xs:
        i,q,ds=x['i'],x['question'],x['docs']
        r=get(B/'relations/raw'/f'{i}.json')[0]
        add(q,ds,[r['prompt'],r['ids'],r['draft_hex']])
        inputs.append(('relations',i,q,ds))
    assert len(cache)==len(by_name)==2280 and len(inputs)==1868
    assert all(not set(v)&{2,7}for v in docs.values())
    rows=[]
    for panel,i,q,ds in inputs:
        main=by_name[(q,*ds)]
        views=[by_name[q,d]for d in ds]
        support=[docs[d]for d in ds]
        scores=[native[q,d]['native']for d in ds]
        rows.append((panel,i,main,views,support,scores))
    return rows,cache

def run(lab,out):
    meta=verify(HERE/'run')
    assert sha(lab/GEN)==meta['models'][GEN]
    assert all(sha(lab/'native-build/bin'/n)==h for n,h in meta['libs'].items())
    rows,natural=data()
    out.mkdir()
    c=circuit()
    rank=source_switch()
    for i in range(16):
        x=bits(i,4)
        v=bits(0xa571,16)+bits(0x13a2,16)+x
        assert c.literal(v)==c.run(v)
        assert number(c.run(v)[:16])==(0x13a2 if i==5 else 0xa571)
    for a,b in [(0,1),(1,0),(0,0),(2**26-1,2**26-2)]:
        for inv in (0,1):
            assert rank.literal(bits(a,26)+bits(b,26)+(inv,))==(int(b>a)^inv,)
    save(out/'inputs.json',rows)
    pins={str(k.relative_to(B.parent.parent)):sha(k) for k in [
          HERE/x for x in ('run/lfm.json','run/freeze.json','contrast/sealed.json','alignment/records.json',
          'branch/sealed.json','branch/grades.lock','together.py','judge.py','switch.py','step','step.c',
          'branch.py','capture.py','alignment/tags.json')]+[SRC/'generation/pulse.py',SRC/'binding/read.c']}
    save(out/'freeze.json',dict(pins=pins,inputs=sha(out/'inputs.json'),selector=c.size(),retrieval=rank.size()))
    print('CIRCUIT FREEZE',sha(out/'freeze.json'),len(rows),len(natural),flush=True)
    counts=Counter()
    seen=set()
    extra={}
    with (out/'responses.jsonl').open('x') as f, (out/'steps.jsonl').open('x') as log, \
            (out/'stderr').open('xb') as err, subprocess.Popen([HERE/'step',lab/GEN],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=err,text=True,env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0')) as cpu:
        def call(p,seq):
            print(len(p),len(seq),*p,*seq,file=cpu.stdin,flush=True)
            tok,end,ext=map(int,cpu.stdout.readline().split())
            assert (tok==7)==bool(end)
            counts['native_steps']+=1
            counts['extensions']+=ext
            return tok
        def ask(p,seq):
            prior=natural[p]
            if prior[:len(seq)]==seq:
                counts['original_hits']+=1
                return prior[len(seq)]
            key=(p,seq)
            if key not in extra:
                extra[key]=call(p,seq)
                print(json.dumps([p,seq,extra[key]],separators=(',',':')),file=log)
            else:
                counts['shared_hits']+=1
            return extra[key]
        for panel,i,main,views,support,scores in rows:
            for p in [main,*views]:
                # Disjoint controls by panel, input length and full vs individual.
                k=panel,len(p),p==main
                if k not in seen:
                    for j,x in enumerate(natural[p]):
                        assert call(p,natural[p][:j])==x
                        counts['control_steps']+=1
                    seen.add(k)
            for mode in ('together','inverted','separate'):
                pick,=rank.run(bits(scores[0],26)+bits(scores[1],26)+(int(mode=='inverted'),))
                view=views[pick]
                a,b=support[pick],support[1-pick]
                prefix=()
                trace=[]
                while True:
                    g=ask(main,prefix)
                    if mode=='separate':
                        m=natural[view][min(len(prefix),len(natural[view])-1)]
                    else:
                        m=ask(view,prefix)
                    x=tuple(map(int,(g in a,g in b,m in a,m in b)))
                    outbits=c.run(bits(g,16)+bits(m,16)+x)
                    token=number(outbits[:16])
                    trace.append([g,m,number(x),outbits[-1],token])
                    counts['decisions']+=1
                    if token==7:
                        break
                    prefix+=token,
                print(json.dumps([panel,i,mode,pick,trace],separators=(',',':')),file=f)
        cpu.stdin.close()
        assert cpu.wait()==0
    assert all(sha(path)==h for path,h in pins.items()) and meta==verify(HERE/'run')
    save(out/'sealed.json',dict(counts=counts,original_controls=len(seen),new_steps=len(extra),
          files={k.name:sha(k) for k in out.iterdir()}))
    print(counts,'unseen steps',len(extra),'seal',sha(out/'sealed.json'))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    run(*[Path(x).resolve() for x in sys.argv[1:]])
