"""RAW: all 50 measured (matched context, prefix) combinations in margin-01.
Changing the prompt qualification changed all 50 margins and two winners.
NODES: exchange the previous prompt K and V rows as a block, the generated
K rows, the generated V rows and the two short-convolution input history
lanes, independently, at the colon. Recompute this last input and every
later layer. All sixteen subsets in both directions, same position and
same preceding generated IDs, six attention and ten convolution blocks.
REFLECT: check the original matched margins without hooks and the previous
winner; demand bitwise agreement of the 65,536 logits for every empty and
full exchange. Duplicate the first matched contrast with sanitizers.
SYNTHESIZE: count effects on the within-set preference, its direction,
the winner and full logit vector separately. A shift toward the alternative
instruction need not be an improvement. This is an internal diagnostic;
no results from the forced prefixes are counted as generated answers.
"""
from collections import defaultdict,Counter
import sys
from pathlib import Path
import os
import subprocess as sp
sys.path.insert(0,str(Path(__file__).resolve().parent))
from margin import HERE,SRC,LAB,R,B,GEN,lines,vocab,parts,original,get,sha,save,validate,cells,requests

def material():
    p=HERE/'margin-01'
    assert get(p/'results.json')['capture']==sha(p/'sealed.json')
    assert all(sha(p/k)==v for k,v in get(p/'sealed.json').items())
    assert all(sha(k)==v for k,v in get(p/'freeze.json')['sources'].items())
    meta=validate(HERE/'mac-build-01')
    assert meta['staged'][GEN]==sha(LAB/GEN)
    old={key:r for (key,_),r in zip(requests(),lines(p/'raw'),strict=True)}
    for j,key,z,prefixes in cells():
        a,b=z['correct'],z['reversed']
        for i,seq in enumerate(prefixes,1):
            refs=[old[j,label,i][0] for label in ('correct','reversed')]
            assert len(a['prompt'])==len(b['prompt']) and seq[-1]==535
            yield (j,i),[len(a['prompt']),len(seq),*a['values'],*a['prompt'],*b['prompt'],*seq],refs

def run(out):
    data=list(material())
    assert len(data)==50
    out.mkdir()
    lib=LAB/'native-build/bin'
    cmd=['clang','-std=gnu11','-UNDEBUG','-Wall','-Wextra','-Werror',
         *['-I'+str(i)for i in [SRC/'binding',R/'llama.cpp/include',R/'llama.cpp/ggml/include']],
         HERE/'carry.c','-L',lib,'-lllama','-lggml','-lggml-base','-lggml-cpu','-lm',
         '-Wl,-rpath,'+str(lib)]
    sp.run([*cmd,'-O3','-o',out/'carry'],check=True)
    sp.run([*cmd,'-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-o',out/'san'],check=True)
    with (out/'input').open('x')as f:
        for k,items,refs in data:print(*items,file=f)
    save(out/'freeze.json',dict(parent=sha(HERE/'margin-01/results.json'),cmd=list(map(str,cmd)),
         sources={str(k):sha(k)for k in [Path(__file__),HERE/'carry.c',SRC/'binding/read.c',out/'input',out/'carry',out/'san']}))
    for name in ('san','carry'):
        with (out/'input').open('rb')as s,(out/(name+'.jsonl')).open('xb')as f,(out/(name+'.log')).open('xb')as e:
            sp.run([out/name,LAB/GEN],input=s.readline() if name=='san'else s.read(),stdout=f,stderr=e,
                   check=True,env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0'))
    assert lines(out/'san.jsonl')==lines(out/'carry.jsonl')[:34]
    save(out/'sealed.json',{p.name:sha(p)for p in out.iterdir()})

def check(out):
    assert all(sha(out/n)==h for n,h in get(out/'sealed.json').items())
    meta=get(out/'freeze.json')
    assert meta['parent']==sha(HERE/'margin-01/results.json') and all(sha(p)==h for p,h in meta['sources'].items())
    it=iter(lines(out/'carry.jsonl'))
    names=['original','prompt','gen_keys','prompt_gen_keys','gen_values','prompt_gen_values','gen_KV',
           'all_KV','conv','prompt_conv','gen_keys_conv','except_gen_values','gen_values_conv',
           'except_gen_keys','gen_KV_conv','all']
    totals=defaultdict(Counter)
    refdata=get(HERE/'margin-01/results.json')['records']
    for ((j,i),items,refs),rec in zip(material(),refdata,strict=True):
        assert rec['j']==j and rec['prefix']==items[-items[1]:]
        sign=1 if items[2]==rec['printed']else -1
        margin=lambda x:sign*(float.fromhex(x[1])-float.fromhex(x[2]))
        assert margin(refs[0])==rec['scores']['correct'][1]!=rec['scores']['reversed'][1]==margin(refs[1])
        for f in range(2):
            assert next(it)==[f,-1,*refs[f],-1,-1]
        for f in range(2):
            a,b=refs[f],refs[1-f]
            for mask,name in enumerate(names):
                s,m,*v,own,peer=next(it)
                assert [s,m]==[f,mask] and len(v)==4
                if mask==0:assert v==a and own==1
                if mask==15:assert v==b and peer==1
                r=totals[name]
                r['n']+=1
                r['logits_changed']+=not own
                r['same_as_donor']+=peer
                delta=margin(v)-margin(a)
                r['margin_changed']+=delta!=0
                r['toward_donor_shift']+=delta*(margin(b)-margin(a))>0
                r['toward_donor_assignment']+=delta*(2*f-1)>0
                r['donor_margin_exact']+=margin(v)==margin(b)
                r['choice_changed']+=v[0]!=a[0]
                r['changed_with_same_original_winners']+=a[0]==b[0]!=v[0]
                r['changed_to_donor']+=a[0]!=b[0]==v[0]
                r['outside_set']+=v[0]not in items[2:4]
    assert next(it,None)is None
    save(out/'results.json',dict(code=sha(__file__),capture=sha(out/'sealed.json'),totals=totals))
    print('name; margin changed, toward donor shift, toward donor assignment, transferred winner, disrupted invariant, identical logits to donor')
    for name,r in totals.items():
        print(name,*(r[k] for k in ('margin_changed','toward_donor_shift','toward_donor_assignment','changed_to_donor','changed_with_same_original_winners','same_as_donor')))

if __name__=='__main__':
    assert __debug__
    out=HERE/sys.argv[2]
    if sys.argv[1]=='run':run(out)
    if sys.argv[1]=='check':check(out)
