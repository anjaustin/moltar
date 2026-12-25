"""Does LFM2 still distinguish the qualification within the active set?

RAW. Existing host cases on confirmed, reversed, uncertain assignments.
The observed greedy confidence often changed even under unchanged IDs.
No training or changes to any case. Treat as development diagnostics.
NODES. Use the two distinct token IDs after a colon in the original
source. Freeze their order by printed position. Rerun ordinary generation
to EOG. Separately, compare the logits on every distinct ordinary answer
prefix immediately before the two candidate minutes, across all three
prompts in its matched group. No human-authored answer prefix.
REFLECT. Check identical prompt except a single token for the opposite
instructions. Require the original winners and the common-prefix
observations to agree at every natural visit. Use one count per matched
group as well as per prefix. Check whether the reversed instruction
decreases the margin of the originally printed assignment and whether
that changes the winner. Check the magnitude for unresolved assignments.
SYNTHESIZE. Report the contrast separately from actual natural answers.
This comparison requires both versions and cannot route a single prompt.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import os
import subprocess as sp
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import HERE,SRC,LAB,R,B,GEN,lines,vocab,parts,original,get,sha,save,validate

def cells():
    table=vocab()
    cols=defaultdict(dict)
    for t,i,x,o in original('host'):
        if t!='24' or x['form'] not in ('correct','reversed','unknown'):continue
        q=x['question']
        a,b=x['docs']
        first=b.split('.')[0]
        p,u=o[:2]
        ds=list(parts(table,p,[a,b]))[1]
        digits=[ds[j+1]for j,v in enumerate(ds)if table[v][1]==b':']
        assert len(set(digits))==len(digits)==2 and len(p)>0
        cut,=[j+1 for j,v in enumerate(u)if table[v][1]==b':']
        assert u[cut]in digits
        k=(q,a,first)
        assert x['form']not in cols[k]
        cols[k][x['form']]=dict(index=i,prompt=p,ids=u,values=digits,cut=cut,bus=x['bus'])
    assert len(cols)==32
    for j,(k,z) in enumerate(sorted(cols.items())):
        p,u,v=[z[f] for f in ('correct','reversed','unknown')]
        assert p['values']==u['values']==v['values']
        assert sum(a!=b for a,b in zip(p['prompt'],u['prompt'],strict=True))==1
        prefixes=sorted(set(tuple(r['ids'][:r['cut']])for r in z.values()))
        yield j,k,z,prefixes

def requests():
    for j,k,z,prefixes in cells():
        for label in ('correct','reversed','unknown'):
            r=z[label]
            for which,prefix in enumerate([(),*prefixes]):
                yield (j,label,which),[len(r['prompt']),*r['values'],len(prefix)if which else -1,*r['prompt'],*prefix]

def collect(out):
    meta=validate(HERE/'mac-build-01')
    assert sha(LAB/GEN)==meta['staged'][GEN]
    out.mkdir()
    lib=LAB/'native-build/bin'
    cmd=['clang','-std=gnu11','-O3','-UNDEBUG','-Wall','-Wextra','-Werror',
         *['-I'+str(i)for i in [SRC/'binding',R/'llama.cpp/include',R/'llama.cpp/ggml/include']],
         HERE/'margin.c','-L',lib,'-lllama','-lggml','-lggml-base','-lggml-cpu','-lm',
         '-Wl,-rpath,'+str(lib),'-o',out/'margin']
    sp.run(cmd,check=True)
    with (out/'input').open('x')as f:
        for k,s in requests():print(*s,file=f)
    save(out/'freeze.json',dict(parent=sha(HERE/'mac-build-01/freeze.json'),cmd=list(map(str,cmd)),
       sources={str(k):sha(k)for k in [HERE/'margin.c',Path(__file__),SRC/'binding/read.c',out/'margin',out/'input']}))
    with (out/'input').open('rb')as s,(out/'raw').open('xb')as f,(out/'log').open('xb')as e:
        sp.run([out/'margin',LAB/GEN],stdin=s,stdout=f,stderr=e,check=True,
               env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0'))
    save(out/'sealed.json',{p.name:sha(p)for p in out.iterdir()})

def measure(out):
    assert all(sha(out/k)==v for k,v in get(out/'sealed.json').items())
    assert all(sha(k)==v for k,v in get(out/'freeze.json')['sources'].items())
    observed={}
    for (key,inputs),x,z in zip(requests(),(out/'input').read_text().splitlines(),lines(out/'raw'),strict=True):
        assert list(map(int,x.split()))==inputs
        observed[key]=z
    table=vocab()
    records=[]
    c=Counter()
    for j,(q,route,line),z,prefixes in cells():
        vals=z['correct']['values']
        bus=z['correct']['bus']
        idx=int(line.index(' '+bus+' ')>line.index(':'))
        winners=[]
        for name,r in z.items():
            a=observed[j,name,0]
            assert [s[0] for s in a]==r['ids'] and a[-1][0]==7
            c['natural_EOG']+=1
            b=prefixes.index(tuple(r['ids'][:r['cut']]))+1
            assert observed[j,name,b]==[a[r['cut']]]
            winners.append(a[r['cut']][0])
        m=[]
        for k,prefix in enumerate(prefixes,1):
            scores={}
            for name in ('correct','reversed','unknown'):
                (w,a,b,h),=observed[j,name,k]
                pair=list(map(float.fromhex,(a,b)))
                assert max(pair)<=float.fromhex(h)
                if w in vals:assert pair[vals.index(w)]==float.fromhex(h)
                c['outside_set']+=w not in vals
                scores[name]=(w,pair[idx]-pair[1-idx])
            m.append(scores)
            records.append(dict(j=j,question=q,route=route,line=line,printed=vals[idx],prefix=prefix,scores=scores))
        c['matched_groups']+=1
        c['unique_prefixes']+=len(m)
        c['same_natural_prefix']+=len(m)==1
        c['same_natural_winner']+=len(set(winners))==1
        for tag,op in [('margin_changed',lambda a,b,c:a[1]!=b[1]),
                       ('toward_reversal',lambda a,b,c:a[1]>b[1]),
                       ('winner_changed',lambda a,b,c:a[0]!=b[0]),
                       ('both_ordinary_ids_supported',lambda a,b,c:a[0]==vals[idx] and b[0]==vals[1-idx]),
                       ('weaker_when_unknown',lambda a,b,c:abs(a[1])>abs(c[1]))]:
            test=[op(v['correct'],v['reversed'],v['unknown'])for v in m]
            c[tag+'_all_prefixes_in_group']+=all(test)
            c[tag+'_any_prefix_in_group']+=any(test)
            c[tag+'_count']+=sum(test)
            c[tag+'_using_confirmed_prefix']+=test[prefixes.index(tuple(z['correct']['ids'][:z['correct']['cut']]))]
    print(c)
    save(out/'results.json',dict(capture=sha(out/'sealed.json'),code=sha(__file__),counts=c,records=records))

if __name__=='__main__':
    assert __debug__
    target=HERE/'margin-01'
    if sys.argv[1]=='run':collect(target)
    if sys.argv[1]=='audit':measure(target)
