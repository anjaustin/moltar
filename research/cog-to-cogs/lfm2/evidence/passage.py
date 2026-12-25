"""Present label-free inference tapes and check all signed interval decisions."""
from array import array
from pathlib import Path
from collections import Counter
import hashlib
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from acquire import audit, capture, CUT, B, src, sha, load, save, old
from align import compile_source
from learn_direct import fields

TOKEN = re.compile(r'\w+|[^\w\s]')
TRACE = '<3IqIIq'
PRIOR = B/'dialogue-02'
PANELS = ('calibration', 'coqa', 'external')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def receipt(path):
    lock = load(path/'sealed.json')
    for k,h in lock['files'].items():
        assert digest(path/k) == h, k
    return lock


def sources():
    proof = capture.integrity()
    assert sha(PRIOR/'sealed.h') == load(src.DIRECT/'trained.json')['inputs']['header']
    headers = [PRIOR/'sealed.h']
    for d in (B/'wikitext2-sets', B/'wikitext2-sets/logic', B/'wikitext2-probability/one',
              B/'wikitext2-probability/run', src.build.SETS):
        headers.extend(d.glob('*.h'))
    d = src.SRC/'integration/dialogue'
    code = [HERE/k for k in ('PLAN.md','acquire.py','passage.py','mem.cpp')]
    code.extend([d/'paths.h',d/'direct/votes.h',d/'direct/align.py',d/'direct/learn_direct.py',
                 HERE.parent/'redteam/independent.py'])
    return dict(parent=proof, code={str(p.relative_to(src.SRC)):sha(p) for p in code},
                headers={str(p.relative_to(audit.ROOT)):sha(p) for p in headers})


def observations(panel):
    if panel == 'external':
        return [dict(story=r['context'],questions=[r['question']]) for r in capture.data()[0]]
    if panel == 'calibration':
        return audit.coqa('train',answers=False)[CUT:]
    assert panel == 'coqa'
    return audit.coqa('validation',answers=False)


def passage_tokens(story):
    # Keep the original reader's lowercase boundaries. A Unicode character
    # can lower to several code points, so align case flags explicitly.
    lower = story.lower()
    flags = [c.isupper() for c in story for _ in c.lower()]
    assert len(flags) == len(lower)
    for m in TOKEN.finditer(lower):
        token = m.group()
        high = flags[m.start():m.end()]
        form = audit.kind(token) | (high[0]<<3) | (all(high)<<4)
        yield token, form, int(token in ('.','?','!'))


def write_input(path, data, lexicon, learn=False):
    assert sys.byteorder == 'little' and array('I').itemsize == 4
    with path.open('xb') as f:
        f.write(struct.pack('<I',len(data)))
        for row in data:
            local = {}
            def token(w):
                if learn:
                    return lexicon.setdefault(w,len(lexicon)+1)
                if w in lexicon:
                    return lexicon[w]
                return local.setdefault(w,len(lexicon)+1+len(local))
            story = row['story']
            raw = list(passage_tokens(story))
            assert tuple(w for w,_,_ in raw) == audit.units(story)
            question = audit.units(row['questions'][0])
            tape = array('I',[len(raw)])
            for w,form,stop in raw:
                tape.extend((token(w), form, stop))
            tape.append(len(question))
            tape.extend(map(token,question))
            if learn:
                # Targets never bind new input symbols, even during training.
                _,lo,hi = next(fields(story,row['answers']))
                target = audit.units(row['answers']['input_text'][0])
                tape.extend((lo,hi,len(target)))
                tape.extend(lexicon.get(w,0) for w in target)
            else:
                assert 'answers' not in row
            tape.tofile(f)


def prepare(folder):
    before = sources()
    folder.mkdir()
    lexicon = {}
    write_input(folder/'fit.input',audit.coqa('train')[:CUT],lexicon,True)
    save(folder/'lexicon',lexicon)
    for panel in PANELS:
        write_input(folder/(panel+'.input'),observations(panel),lexicon)
    assert before == sources()
    save(folder/'sealed.json',dict(sources=before, tokens=len(lexicon),
                                  files={p.name:digest(p) for p in folder.iterdir()}))
    print('Inputs',sha(folder/'sealed.json'),'vocabulary',len(lexicon))


def training(path, rows):
    data = list(struct.iter_unpack(TRACE+'3I',path.read_bytes()))
    counts = Counter()
    for row,(n,a,b,s,c,d,t,lo,hi,hit) in zip(rows,data,strict=True):
        text = audit.units(row['story'])
        answer = audit.units(row['answers']['input_text'][0])
        assert 0<=a<b<=n==len(text) and 0<=c<d<=n and s>=t
        assert hit == (text[a:b]==answer)
        idx = [i for i in range(n) if text[i:i+len(answer)] == answer]
        _,left,right = next(fields(row['story'],row['answers']))
        if idx:
            want = next((i for i in idx if left<=i and i+len(answer)<=right),idx[0])
            assert (lo,hi)==(want,want+len(answer))
        else:
            assert (lo,hi)==(0,0)
        counts.update(turns=1, intervals=n*(n+1)//2, available=int(bool(idx)),
                      correct=hit, updates=int(bool(idx) and not hit))
    return counts


def run(inputs, out, backend):
    before = receipt(inputs)
    assert before['sources'] == sources()
    out.mkdir()
    assert backend in ('switch','scalar')
    flags = ['-DARITHMETIC_REPLAY'] if backend=='scalar' else []
    compile_source(B,PRIOR,HERE/'mem.cpp',out/'reader',flags)
    command = lambda mode,panel,name: [out/'reader',mode,inputs/(panel+'.input'),out/name,out/'weights']
    subprocess.run(command('train','fit','fit'),check=True)
    stats = training(out/'fit.trace',audit.coqa('train')[:CUT])
    with (out/'weights').open('rb') as f:
        count,=struct.unpack('<Q',f.read(8))
        weights = dict(struct.iter_unpack('<Qq',f.read()))
    assert count == len(weights) and max(map(abs,weights.values()))<=CUT*(CUT+1)//2
    save(out/'trained.json',dict(inputs=sha(inputs/'sealed.json'), training=stats, backend=backend,
         cells=count, nonzero=sum(v!=0 for v in weights.values()),
         files={p.name:digest(p) for p in out.iterdir()}))
    print('Frozen',backend,sha(out/'trained.json'),dict(stats),'addresses',count,flush=True)
    sizes = {}
    for panel in PANELS:
        for mode in (['read'] if panel=='calibration' else ['read','blind']):
            key = panel if mode=='read' else panel+'-blind'
            subprocess.run(command(mode,panel,key),check=True)
            sizes[key] = (out/(key+'.field')).stat().st_size//8
            print(backend,key,sizes[key],'intervals',flush=True)
    assert before == receipt(inputs) and before['sources']==sources()
    assert all(sha(out/k)==v for k,v in load(out/'trained.json')['files'].items())
    save(out/'sealed.json',dict(sizes=sizes,files={p.name:digest(p) for p in out.iterdir()}))
    print('Sealed',sha(out/'sealed.json'))


def compare(left,right):
    a,b = receipt(left),receipt(right)
    for k in ('inputs','training','cells','nonzero'):
        assert load(left/'trained.json')[k]==load(right/'trained.json')[k]
    for k,h in a['files'].items():
        if k not in ('reader','trained.json'):
            assert h==b['files'][k],k
    assert a['sizes']==b['sizes']
    print('Same training, weights, winners, runners and all scores:',a['sizes'])


if __name__=='__main__':
    assert __debug__
    if sys.argv[1] in ('switch','scalar'):
        run(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[1])
    elif sys.argv[1]=='prepare':
        prepare(Path(sys.argv[2]))
    else:
        assert sys.argv[1]=='compare'
        compare(*map(Path,sys.argv[2:]))
