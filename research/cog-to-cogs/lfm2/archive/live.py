"""Transfer of the frozen address and follow circuit to distinct archived prompts.

RAW: the first 100 paired tests, every named-time question in the original
studies 23 and 24 (including unknown and reversed), and all 496 in study 27.
No changes to wording or exclusions. These are exposed development panels.
Phone: the complete historical handset subsets, including both labels.

NODES: send each device just question and both passages. Compute scores with
native full-row MaxSim and original CoQA opening votes on the device. Pool
votes over sentences, taking the containing document as the source. Use
the same compiled follow.py operations, sized to the actual document. Every
token goes back into the complete, unchanged prompt. No teacher signals.

REFLECT: ordinary LFM2 vs the switch from separate prefills through EOG in
alternating order. Require exact prompt equality. Check old ordinary winners,
all gates, source positions, both partners, and the existing complete grades.
Do not tune on failures. The files consumed on device contain no prior replies.
"""
from pathlib import Path
import sys
import json
import os
import secrets
import shlex
import subprocess as sp
sys.path.insert(0,str(Path(__file__).resolve().parent))
from follow import B,HERE,SRC,GEN,sha,get,save,vocab,source_switch,wiring
from capture import D,COL,verify
from judge import decode

ROOT=SRC.parent.parent
R=ROOT/'research'
NDK=Path(os.environ['TMPDIR']).resolve()/'opencode/moltar-decision-ntw0ud4u/android-ndk-r27d'
LAB=Path(os.environ['TMPDIR']).resolve()/'opencode/state-e2e.1cw7fkac'
TOOL=NDK/'toolchains/llvm/prebuilt/darwin-x86_64/bin'
LIBS=('libc++_shared.so','libggml-base.so','libggml-cpu.so','libggml.so','libllama.so')
LOCKS={B/'binding-fresh/records.lock':'0fa9f74b229bcc42aa36be58149cfc52d3ed40c9d1b35b20e66a871856913b49',
  SRC/'relations/transfer.jsonl':'fdc733e0caefdbecf558f3d6145991d80d57e1db4b0f4f56f22fee6eb9949e3b',
  SRC/'challenge/cases.jsonl':'a0d41a420cf02621d080cb4605986b4a1957f994d4ef0e49667e44d6e977d84d',
  SRC/'challenge/labels.jsonl':'01341704e1cd7475ac7ba745e0c258c721fe4724dd3411e3628801f80068d155',
  HERE/'follow.py':'0036a9047c8d9193daf73195dfc8237dda833b15d750a1a65b03ca266a016810',
  HERE/'together.py':'06e0f78321fa09632f97629074a63aabc61c20138a7fbe9b65efef79f989c349',
  SRC/'generation/pulse.py':'1e95e6336af182f9b860134beb601e3c21d7bbfb39c78da49feffe62728b4362',
  B/'natural/device.py':'5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1'}

def lines(path):
    return list(map(json.loads,path.read_bytes().splitlines()))

def original(device):
    assert all(sha(k)==h for k,h in LOCKS.items())
    d=B/'binding-fresh'
    assert all(sha(d/k)==h for k,h in get(d/'records.lock').items())
    samples=get(d/'freeze.json')['examples']
    for i,x in enumerate(samples):
        v=lines(d/f'{device}-{i//4}.jsonl')
        at=(i%4)//2*12+(i%2)*2
        assert v[at][4]==x['prompt'] and v[at+1][1]==-1
        yield 'fresh',i,x,[x['prompt'],*v[at+1][2:]]
    for test,path in [('23','relations/transfer.jsonl'),('24','challenge/cases.jsonl')]:
        folder=B/('relations/transfer' if test=='23' else 'challenge')
        for x in lines(SRC/path):
            if x['platform']!=device:continue
            for k,bus in enumerate('KM'):
                r=get(folder/device/f"{x['j']}-{k}.json")[0]
                assert x['replies']['time_'+bus]==bytes.fromhex(r['draft_hex']).decode()
                yield test,2*x['j']+k,dict(x,question=f'What time does bus {bus} leave?',bus=bus),[r['prompt'],r['ids'],r['draft_hex']]
    if device=='host':
        for x in lines(SRC/'challenge/labels.jsonl'):
            r=get(B/f"challenge/labels/raw/{x['i']}.json")[0]
            assert x['answer']==bytes.fromhex(r['draft_hex']).decode()
            yield '27',x['i'],x,[r['prompt'],r['ids'],r['draft_hex']]

def parts(table,p,docs):
    def txt(ids):return b''.join(table[i][1]for i in ids).decode()
    start=next(i for i in range(len(p)) if txt(p[1:i]).endswith('\nContext:\n'))
    for d in docs:
        end=next(i for i in range(start+1,len(p)) if txt(p[start:i])==d)
        yield p[start:end]
        assert txt([p[end]])=='\n'
        start=end+1

def compile_all(where,device):
    phone=device=='phone'
    cc=str(TOOL/'aarch64-linux-android34-clang') if phone else 'clang'
    ld=cc+'++'
    lib=LAB/('android34' if phone else 'native-build')/'bin'
    includes=[R/'colbert',R/'memory',R/'llama.cpp/include',R/'llama.cpp/ggml/include']
    flags=['-Wall','-Wextra','-Werror','-O3','-UNDEBUG']
    refs=[HERE/'live.c',R/'colbert/colbert.c',R/'colbert/maxsim_ref.c',R/'evidence/features.c',R/'evidence/score.c']
    objs=[]
    cmds=[]
    for f in refs:
        obj=where/(f.stem+'.o')
        cmd=[cc,*flags,'-std=gnu11','-DMOLTAR_LINK_LLAMA','-MMD',*[f'-I{p}'for p in includes],'-c',f,'-o',obj]
        cmds.append(cmd)
        sp.run(cmd,check=True)
        objs.append(obj)
    r=B/'direct-02/cells'
    sets=B/'wikitext2-sets'
    prob=B/'wikitext2-probability'
    paths=[r,D,D.parent,B/'dialogue-02',sets,sets/'logic',SRC/'sets',prob/'one',prob/'run']
    cmd=[ld,*flags,'-std=c++17','-Wno-return-type','-Wno-unqualified-std-cast-call','-MMD',
         *[item for p in paths for item in ('-iquote',p)],'-c',HERE/'live.cpp','-o',where/'reader.o']
    cmds.append(cmd)
    sp.run(cmd,check=True)
    cmd=[ld,where/'reader.o',*objs,'-L',lib,'-lllama','-lggml','-lggml-base','-lggml-cpu','-lm',
         '-Wl,-rpath,'+('$ORIGIN' if phone else str(lib)),'-o',where/'lfm-fabric']
    cmds.append(cmd)
    sp.run(cmd,check=True)
    sources={}
    for f in where.glob('*.d'):
        for k in shlex.split(f.read_text().replace('\\\n',' ').split(': ',1)[1]):
            sources[k]=sha(k)
    assert all(str(r/name) in sources for name in ('features.h','votes.h','aligned.cpp'))
    return dict(sources=sources,commands=[shlex.join(map(str,x))for x in cmds],
                compiler=sp.check_output([ld,'--version'],text=True).splitlines()[0])

def files(where,device):
    items={'lfm-fabric':where/'lfm-fabric','open.model':B/'direct-02/train/full.model',
           GEN:LAB/GEN,COL:LAB/COL,'inputs':where/'inputs','taps':where/'taps'}
    if device=='phone':
        items.update({k:LAB/'android34/bin'/k for k in LIBS})
    return items

def setup(where,device):
    assert device in ('phone','host')
    m=verify(HERE/'run')
    where.mkdir(mode=0o700)
    table=vocab()
    widths=set()
    index=[]
    with (where/'inputs').open('x') as t:
        for tag,i,x,r in original(device):
            q,docs=x['question'],x['docs']
            decode(table,q,docs,r)
            assert all(s.isascii() and '\n'not in s for s in [q,*docs])
            print(q,*docs,sep='\n',file=t)
            widths.update(len(d)for d in parts(table,r[0],docs))
            index.append((tag,i))
    assert len(index)==(208 if device=='phone' else 996)
    with (where/'taps').open('x') as t:
        def emit(c):
            print(c.inputs,len(c.ops),len(c.outputs),file=t)
            for op in c.ops:print(*op,file=t)
            print(*c.outputs,file=t)
        emit(source_switch())
        for n in sorted(widths):
            print(n,file=t)
            emit(wiring(n))
    build=compile_all(where,device)
    staged={n:sha(p) for n,p in files(where,device).items()}
    assert all(staged[k]==h for k,h in m['models'].items())
    assert staged['open.model']==get(HERE/'opening/inputs.json')['checkpoint']
    if device=='host':assert all(sha(LAB/'native-build/bin'/k)==v for k,v in m['libs'].items())
    save(where/'freeze.json',dict(index=index,source=sha(__file__),pins={str(k):v for k,v in LOCKS.items()},
        build=build,device=device,staged=staged,parent=sha(HERE/'run/freeze.json'),widths=sorted(widths)))
    print('Build',device,len(index),sorted(widths),sha(where/'freeze.json'),flush=True)

def validate(where):
    meta=get(where/'freeze.json')
    assert meta['source']==sha(__file__) and meta['parent']==sha(HERE/'run/freeze.json')
    assert all(sha(k)==v for d in [meta['build']['sources'],meta['pins']] for k,v in d.items())
    assert meta['staged']=={k:sha(p) for k,p in files(where,meta['device']).items()}
    return meta

def host(where):
    m=validate(where)
    f=files(where,'host')
    with (where/'raw').open('xb')as out,(where/'log').open('xb')as err:
        sp.run([f[k] for k in ['lfm-fabric',COL,GEN,'open.model','taps','inputs']]+['0',str(len(m['index']))],
               env=dict(os.environ,LLAMA_ARG_N_GPU_LAYERS='0'),stdout=out,stderr=err,check=True)
    assert len(lines(where/'raw'))==len(m['index']) and m==validate(where)
    save(where/'sealed.json',{k:sha(where/k)for k in ('freeze.json','raw','log')})
    print('Sealed host',sha(where/'sealed.json'))

def handset(where):
    assert sha(B/'natural/device.py')==LOCKS[B/'natural/device.py']
    sys.path.insert(0,str(B/'natural'))
    import device
    device.OUT=where
    class Phone(device.Device):
        def stop(self):
            assert not self.remote('''for pid in $(pidof lfm-fabric); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
    d=Phone(where)
    assert d.call('get-devpath').startswith(b'usb:') and d.shell('getprop ro.product.cpu.abi')=='arm64-v8a'
    return d

def phone(where):
    m=validate(where)
    d=handset(where)
    assert not d.owner.exists() and not (where/'setup.json').exists()
    before=d.snapshot()
    save(where/'setup.json',dict(freeze=sha(where/'freeze.json'),state=d.health_check()))
    secret=secrets.token_hex(24)
    directory=d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg=dict(before=before,serial=d.serial,dir=directory,secret=secret,staged=m['staged'])
    save(d.owner,d.cfg)
    try:
        for k,f in files(where,'phone').items():d.call('push',str(f),directory+'/'+k)
        d.remote('chmod 700 lfm-fabric')
        assert d.inventory()==m['staged']
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1]==b'6-7'
        for i in range(0,len(m['index']),16):
            n=min(16,len(m['index'])-i)
            state=d.health_check()
            data=d.remote(f'exec taskset c0 ./lfm-fabric {COL} {GEN} open.model taps inputs {i} {n}')
            with (where/f'{i}.jsonl').open('xb')as f:f.write(data)
            assert [r[0]for r in lines(where/f'{i}.jsonl')]==list(range(i,i+n))
            save(where/f'{i}.state',state)
        assert d.inventory()==m['staged']
    finally:
        d.cleanup()
    assert m==validate(where) and get(where/'cleanup.json')['removed']==m['staged']
    save(where/'sealed.json',{f.name:sha(f)for f in where.iterdir() if f.suffix in ('.state','.jsonl','.json')})
    print('Sealed phone',sha(where/'sealed.json'))

if __name__=='__main__':
    assert __debug__ and len(sys.argv) in (3,4)
    action=sys.argv[1]
    p=Path(sys.argv[2]).resolve()
    if action=='setup':setup(p,sys.argv[3])
    elif action=='host':host(p)
    elif action=='phone':phone(p)
    elif action=='cleanup' and (p/'owner.json').is_file():handset(p).cleanup()
    else:raise ValueError(action)
