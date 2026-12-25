"""RAW: the full study 24 matched triples on the original two devices.
NODES: distinguish changing text, quantized rows, all pairwise similarities,
winning token and final retrieval sum. Keep source and query bytes fixed.
REFLECT: replay score arithmetic using each quantized vector, and compare
only the identical prompt pairs to the measurements on each device.
SYNTHESIZE: locate the first loss of the qualification distinction.
"""
from pathlib import Path
import sys
import os
import subprocess as sp
import math
import struct
import json
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import COL,LAB,HERE,R,original,validate,sha,get,save,lines

def collect(out):
    host=HERE/'mac-build-01'
    meta=validate(host)
    assert sha(LAB/COL)==meta['staged'][COL]
    docset={(x['question'],x['docs'][1]) for panel,j,x,_ in original('host')
            if panel=='24' and x['form'] in ('correct','reversed','unknown')}
    out.mkdir()
    obj=[host/name for name in ('colbert.o','maxsim_ref.o','features.o','score.o')]
    src=HERE/'matches.c'
    lib=LAB/'native-build/bin'
    cmd=['clang','-std=gnu11','-O3','-Wall','-Wextra','-Werror','-UNDEBUG','-DMOLTAR_LINK_LLAMA',
         *['-I'+str(i)for i in [R/'colbert',R/'memory',R/'llama.cpp/include',R/'llama.cpp/ggml/include']],
         src,*obj,'-L',lib,'-lllama','-lggml','-lggml-base','-lggml-cpu','-lm','-Wl,-rpath,'+str(lib),'-o',out/'matches']
    sp.run(cmd,check=True)
    with (out/'pairs').open('x')as f:
        for q,d in sorted(docset):print(q,d,sep='\t',file=f)
    save(out/'freeze.json',dict(parent=sha(host/'freeze.json'),cmd=list(map(str,cmd)),sources={
        str(k):sha(k)for k in [Path(__file__),src,out/'matches',out/'pairs',*obj]}))
    with (out/'pairs').open('rb')as f,(out/'raw').open('xb')as result,(out/'log').open('xb')as err:
        sp.run([out/'matches',LAB/COL],stdin=f,stdout=result,stderr=err,check=True,
               env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0'))
    save(out/'sealed.json',{p.name:sha(p)for p in out.iterdir()})

def f32(x):
    return struct.unpack('f',struct.pack('f',x))[0]

def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))

def vector(t):
    v=bytes.fromhex(t[3])
    return struct.unpack('b'*len(v),v)

def unit(t):
    return bytes.fromhex(t[2]).decode()

def norm(v):
    return f32(1/f32(math.sqrt(dot(v,v))))

def audit(out):
    assert all(sha(out/n)==h for n,h in get(out/'sealed.json').items())
    assert all(sha(k)==v for k,v in get(out/'freeze.json')['sources'].items())
    values={}
    groups=defaultdict(dict)
    for text,raw in zip((out/'pairs').read_text().splitlines(),lines(out/'raw'),strict=True):
        q,d=text.split('\t')
        qs,ds,s,matches=raw
        qv,dv=map(lambda z:list(map(vector,z)),(qs,ds))
        assert len(qv)==32 and len(matches)==32
        cos=[]
        for y,(k,val) in zip(qv,matches,strict=True):
            scores=[f32(dot(y,z)*norm(z)) for z in dv]
            assert scores.index(max(scores))==k
            row=[f32(x*norm(y))for x in scores]
            assert float.fromhex(val)==row[k]
            cos.append(row)
        assert s==math.floor(sum(max(row)for row in cos)*1e6+.5)
        assert (q,d) not in values
        values[q,d]=(raw,cos)
        form='unknown' if 'unknown' in d else ('reversed' if 'reversed' in d else 'correct')
        groups[q,d.split('.')[0]][form]=(q,d)
    counts=Counter()
    changed=Counter()
    for triple in groups.values():
        assert set(triple)=={'correct','reversed','unknown'}
        (q1,d1,s1,m1),c1=values[triple['correct']]
        (q2,d2,s2,m2),c2=values[triple['reversed']]
        (q3,d3,s3,m3),c3=values[triple['unknown']]
        assert q1==q2==q3
        counts['distinct_triples']+=1
        counts['equal_lengths']+=len(d1)==len(d2)
        counts['equal_scores']+=s1==s2
        counts['equal_maxima_and_rows']+=m1==m2
        counts['equal_all_cosines']+=c1==c2
        counts['equal_to_unknown_maxima']+=m1==m3
        counts['equal_to_unknown_scores']+=s1==s3
        counts['total_winners']+=len(m1)
        counts['same_per_query_token']+=sum(a==b for a,b in zip(m1,m2,strict=True))
        if len(d1)==len(d2):
            for i,(a,b) in enumerate(zip(d1,d2,strict=True)):
                counts['rows']+=1
                if a[3]!=b[3]:
                    counts['different_vectors']+=1
                    changed[unit(a)+' -> '+unit(b)]+=1
                    counts['changed_cosines']+=sum(x[i]!=y[i]for x,y in zip(c1,c2,strict=True))
                    counts['changed_rows_winning']+=any(k==i for k,v in m1+m2)
    print(counts,changed)
    save(out/'findings.json',dict(capture=sha(out/'sealed.json'),counts=counts,changes=changed))

def check(out,folder):
    assert all(sha(out/n)==h for n,h in get(out/'sealed.json').items())
    rows={(q,d):raw[2]for line,raw in zip((out/'pairs').read_text().splitlines(),lines(out/'raw'),strict=True)
          for q,d in [line.split('\t')]}
    assert get(folder/'results.json')['samples']==sha(folder/'graded.json')
    checked=Counter()
    for x in get(folder/'graded.json'):
        if x['panel']=='24' and x['form']in ('correct','reversed','unknown'):
            q='What time does bus '+x['requested']+' leave?'
            assert x['scores'][1]==rows[q,x['docs'][1]]
            checked[x['form']]+=1
    save(out/(folder.name+'.json'),dict(code=sha(__file__),results=sha(folder/'results.json'),
        capture=sha(out/'sealed.json'),checked=checked))
    print(folder.name,checked)

if __name__=='__main__':
    assert __debug__
    out=HERE/'matches-01'
    if sys.argv[1]=='collect':collect(out)
    if sys.argv[1]=='audit':audit(out)
    if sys.argv[1]=='check':check(out,Path(sys.argv[2]))
