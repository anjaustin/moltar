"""First turns of ALL 500 CoQA validation conversations; development only.

RAW: first turns require no invented history. Full original stories and
questions, no added QA examples or answer prefix. No retrieval decision for
one document. Use the existing all-sentence opening of the one-bit reader.
NODES: keep LFM2's entire context. Run its unchanged greedy trajectory,
follow.py with the original learned opening, a one-token advance (next),
and the start_position.py synchronized_space control. That last connection
compares the first generated token to the source token after stripping one
leading space byte from the *source* only, then reads successors. Only allow
entry immediately after the first emission. All arms keep EOG and pass
every emission back through the model.
REFLECT: check the native prompt, tokenization and the original one-bit
address, all controls and exact unpadded arithmetic independently. Cache
only on the identical prompt and entire emitted prefix. One question per
story, so all comparisons are at the identical starting state. No truncation.
SYNTHESIZE: score complete responses with the prior normalized exact and
word F1 definitions. Report exact gains, losses and every changed response.
No passing threshold, optimization or pressure to make a change.
"""
from pathlib import Path
import sys
import re
from array import array
from collections import Counter
import ctypes as ct
import os
import json
import struct
import subprocess as sp
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reach import w,P,OP,vocab,LAB,GEN,verify
from judge import prompt
from follow import wiring,bits,number
from capture import HERE,SRC,B,sha,save,get

def source():
    assert all(sha(OP/k)==v for k,v in get(OP/'records.json').items())
    assert sha(OP/'cells-coqa.txt')==sha(OP/'train-coqa.txt')
    choices=iter((OP/'cells-coqa.txt').read_text().splitlines())
    for x in w.A.build.dataset(B,'validation'):
        raw=x['story']
        mem=w.A.Evidence(raw)
        _,s,k=map(int,next(choices).split())
        start=list(re.finditer(r'\w+|[^\w\s]',raw))[sum(map(len,mem.lines[:s]))+k].start()
        yield raw,x['questions'][0],len(raw[:start].encode())
        for _ in x['questions'][1:]:next(choices)
    assert next(choices,None)is None

def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))

def setup(out):
    meta=verify(HERE/'run')
    assert sha(LAB/GEN)==meta['models'][GEN]
    lib=LAB/'native-build/bin'
    assert all(sha(lib/k)==h for k,h in meta['libs'].items())
    assert get(HERE/'follow/freeze.json')['code']==sha(HERE/'follow.py')
    assert get(HERE/'follow/freeze.json')['step']==sha(HERE/'step')
    r=SRC.parent
    out.mkdir()
    flags=['clang','-std=gnu11','-O3','-Wall','-Wextra','-Werror','-UNDEBUG']
    cmd=[*flags,*['-I'+str(k)for k in (r/'memory',r/'llama.cpp/include',r/'llama.cpp/ggml/include')],
         HERE/'pack_first.c','-L',lib,'-lllama','-lggml','-lggml-base','-lggml-cpu',
         '-Wl,-rpath,'+str(lib),'-o',out/'pack']
    tap=[*flags,'-dynamiclib',HERE/'taps.c','-o',out/'taps.dylib']
    sp.run(cmd,check=True)
    sp.run(tap,check=True)
    with (out/'questions').open('xb')as f:
        for story,q,at in source():
            f.write(struct.pack('<I',at))
            for text in (story,q):
                b=text.encode()
                f.write(struct.pack('<I',len(b))+b)
    with (out/'questions').open('rb')as f,(out/'input').open('xb')as t,(out/'token_log').open('xb')as e:
        sp.run([out/'pack',LAB/GEN],stdin=f,stdout=t,stderr=e,check=True)
    examples=read(out/'input')
    assert len(examples)==500
    table=vocab()
    for (at,i,j,p),(story,q,pos)in zip(examples,source(),strict=True):
        assert i<j and at==pos and p[0]==1
        assert b''.join(table[z][1] for z in p[1:])==prompt(dict(question=q,docs=[story]),dict(passage_ids=[0],history_ids=[]))
        assert b''.join(table[z][1]for z in p[i:j])==story.encode()
        assert not any(table[z][0]for z in p[i:j])
    files=[HERE/k for k in ('first_qa.py','step','step.c','taps.c','pack_first.c','follow.py','pieces.txt',
           'score_first.py','reference-01/starts.json','opening/records.json','run/freeze.json')]
    files.extend([SRC/'generation/pulse.py',r/'memory/prompt_builder.h',SRC/'integration/dialogue/metrics.py',
                  *list(out.iterdir())])
    save(out/'freeze.json',dict(sources={str(p):sha(p)for p in files},commands=[list(map(str,x))for x in (cmd,tap)],
         generator=meta['models'][GEN],validation=w.A.build.FILES['validation'],n=len(examples),
         width=max(j-i for a,i,j,p in examples),checkpoint=get(OP/'inputs.json')['checkpoint']))

class Network:
    def __init__(self,out,n):
        self.net=wiring(n)
        self.state=bytearray(2+self.net.inputs+len(self.net.ops))
        self.state[1]=1
        ops=array('i',(q for row in self.net.ops for q in row))
        self.ops=(ct.c_int32*len(ops)).from_buffer(ops)
        self.v=(ct.c_ubyte*len(self.state)).from_buffer(self.state)
        self.execute=ct.CDLL(str(out/'taps.dylib')).evaluate
        self.execute.argtypes=[ct.c_int,ct.c_int,ct.POINTER(ct.c_int32),ct.POINTER(ct.c_ubyte)]
        self.execute.restype=None
        self.first=set()
    def run(self,pins):
        assert len(pins)==self.net.inputs
        self.state[2:2+len(pins)]=pins
        self.execute(self.net.inputs,len(self.net.ops),self.ops,self.v)
        z=bytes(self.state[k] for k in self.net.outputs)
        key=z[16:19]
        if key not in self.first:
            assert bytes(self.net.run(pins))==z
            self.first.add(key)
        return z

def run(out):
    meta=get(out/'freeze.json')
    assert all(sha(k)==h for k,h in meta['sources'].items()) and sha(LAB/GEN)==meta['generator']
    n=meta['width']
    net=Network(out,n)
    table=vocab()
    c=Counter()
    with (out/'raw').open('x')as f,(out/'log').open('xb')as e,sp.Popen([HERE/'step',LAB/GEN],
           stdin=sp.PIPE,stdout=sp.PIPE,stderr=e,text=True,env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0'))as cpu:
        for index,(at,i,j,p)in enumerate(read(out/'input')):
            doc=p[i:j]
            size=len(doc)
            location=[k for k,wid in enumerate(doc)for _ in table[wid][1]][at]
            mask=bytes([1])*size+bytes(n-size)
            bank=bytes(x for t in doc for x in bits(t,16))+bytes((n-size)*16)
            seen={}
            results={}
            for mode in ('full','follow','next','synchronized_space'):
                start=location+(mode in ('next','synchronized_space'))
                pointer=bytes(k==start for k in range(n))
                live=closed=0
                active=bytes(n)
                path=()
                trace=[]
                while True:
                    if path not in seen:
                        print(len(p),len(path),*p,*path,file=cpu.stdin,flush=True)
                        g,end,ext=map(int,cpu.stdout.readline().split())
                        assert (g==7)==bool(end)
                        seen[path]=g
                        c['cpu']+=1
                        c['extend']+=ext
                    g=seen[path]
                    y=g
                    hit=0
                    if mode!='full':
                        # Do not create any successor past the end at a padded site.
                        if mode=='synchronized_space':
                            before=bytes(len(path)==1 and table[wrd][1].removeprefix(b' ')==table[path[0]][1]
                                         for wrd in doc[:-1])
                        else:before=bytes(bool(path)and v==path[-1]for v in doc[:-1])
                        prev=before+bytes(n-size+1)
                        asked=bytes(v==g for v in doc)+bytes(n-size)
                        flags=bytes([live,closed,0,0,start<size])
                        z=net.run(prev+asked+active+pointer+mask+flags+bytes(bits(g,16))+bank)
                        y=number(z[:16])
                        hit,live,closed=z[16:19]
                        active=z[19:19+n]
                        pointer=z[19+n:]
                    assert (g==7)==(y==7)
                    trace.append([g,y,hit,live,closed])
                    c['observations']+=1
                    if y==7:break
                    path+=y,
                results[mode]=trace
                c['natural']+=1
            print(json.dumps([index,location,results],separators=(',',':')),file=f,flush=True)
        cpu.stdin.close()
        assert cpu.wait()==0
    assert c['natural']==2000 and all(sha(k)==h for k,h in meta['sources'].items())
    save(out/'sealed.json',dict(files={p.name:sha(p)for p in out.iterdir()},counts=c))
    print('sealed',sha(out/'sealed.json'),c)

if __name__=='__main__':
    assert __debug__
    folder=HERE/sys.argv[2]
    if sys.argv[1]=='setup':setup(folder)
    elif sys.argv[1]=='run':run(folder)
