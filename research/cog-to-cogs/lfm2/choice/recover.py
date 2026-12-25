"""Append a checked recovery in a new folder. Leave the first, failed capture untouched."""
from collections import Counter
from pathlib import Path
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect as cap
from collect import sha, get, save, SRC, GEN, QA

FAILED = 'f2073f25f95088213474b3f9e4d8680785f9504316f758f0749e096877b4e00b'
PARTIAL = ['46485554a31e427a6cd8fc96ea48593e734d84f5137d6639f9c74e7e601d4262',
           'f02b9485a21aa99fcb093c85f5c90e4af5d2749e1597bd9c7e991f5a9f91f74a',
           '712e2bb8434d6b54d97b61108de04dad8c8d9ba92ae4cb9d5b60bdab53bbbb54']


def inspect(src, lab):
    assert sha(src/'freeze.json') == FAILED and not (src/'sealed.json').exists()
    lock = get(src/'freeze.json')
    assert cap.pins(lab) == lock['lock']
    assert all(sha(src/k) == h for k, h in lock['files'].items())
    assert b'm<=CTX-n' in (src/'worker2.log').read_bytes()
    expected = {i: p for i, _, _, p in map(json.loads, (src/'input').read_bytes().splitlines())}
    assert len(expected) == lock['counts']['requested']
    completed, missing = {}, []
    for j, digest in enumerate(PARTIAL):
        fn = src/f'worker{j}.jsonl'
        assert sha(fn) == digest
        chunk = list(expected)[j::lock['workers']]
        old = list(map(json.loads, fn.read_bytes().splitlines()))
        assert [i for i, _ in old] == chunk[:len(old)]
        completed.update(old)
        missing.extend(chunk[len(old):])
    assert len(completed) == 732 and len(missing) == 14 and missing[0] == 6734
    return expected, completed, missing, {p.name: sha(p) for p in src.iterdir()}


def compile_cpu(out, lab):
    lib = lab/'native-build/bin'
    cmd = ['clang', '-std=gnu11', '-O3', '-UNDEBUG', '-Wall', '-Wextra', '-Werror',
           '-I'+str(SRC/'binding'), '-I'+str(SRC.parent/'llama.cpp/include'),
           '-I'+str(SRC.parent/'llama.cpp/ggml/include'), HERE/'natural.c', '-L', lib,
           '-lllama', '-lggml', '-lggml-base', '-lggml-cpu', '-Wl,-rpath,'+str(lib), '-o', out/'native']
    subprocess.run(cmd, check=True)
    return sha(out/'native')


def recover(src, out, lab):
    expected, completed, missing, files = inspect(src, lab)
    out.mkdir()
    binary = compile_cpu(out, lab)
    controls = list(expected)[:3]
    # Perform all comparisons before addressing the prompt that exhausted
    # the small diagnostic context. Every response has the same EOG test.
    order = [*controls, *missing[1:], missing[0]]
    inputs = ''.join(' '.join(map(str, (i, len(expected[i]), *expected[i])))+'\n' for i in order)
    receipt = dict(previous=files, missing=missing, controls=controls, binary=binary,
                   code={k: sha(HERE/k) for k in ('natural.c', 'recover.py')})
    save(out/'recovery.json', receipt)
    with (out/'native.log').open('xb') as err, (out/'steps').open('xb') as f:
        subprocess.run([out/'native', lab/GEN], input=inputs.encode(), stdout=f,
                       env=dict(os.environ, LLAMA_ARG_N_GPU_LAYERS='0'), stderr=err, check=True)
    assert inspect(src, lab)[-1] == files
    assert receipt == get(out/'recovery.json') and sha(out/'native') == binary
    assert all(sha(HERE/k) == h for k, h in receipt['code'].items())
    table = cap.vocab()
    steps = iter((out/'steps').read_text().splitlines())
    verified = Counter()
    for j in order:
        result = []
        while True:
            i, pos, token, old, end = map(int, next(steps).split())
            assert i == j and pos == len(expected[i])+len(result)
            assert old == (token if pos <= 3072 else -1)
            assert end == bool(table[token][0])
            result.append(token)
            verified['shared_steps'] += old == token
            verified['additional_steps'] += old == -1
            if end:
                break
        if j in completed:
            assert completed[j] == result
            verified['old_controls'] += 1
        else:
            completed[j] = result
            verified['recovered'] += 1
        if j == missing[0]:
            verified['long_steps'] = len(result)
    assert next(steps, None) is None and completed.keys() == expected.keys()
    for name in ('input', 'freeze.json', 'feedback.json', 'token.log'):
        with (out/name).open('xb') as f:
            f.write((src/name).read_bytes())
        assert sha(out/name) == files[name]
    counts = Counter(controls=verified['old_controls'])
    for k in range(len(PARTIAL)):
        with (out/f'worker{k}.jsonl').open('x') as f:
            for i in list(expected)[k::len(PARTIAL)]:
                ids = completed[i]
                assert ids[-1] == 7 and [t for t in ids if table[t][0]] == [7]
                try:
                    b''.join(table[t][1] for t in ids[:-1]).decode()
                except UnicodeDecodeError:
                    counts['invalid_utf8'] += 1
                print(json.dumps([i, ids], separators=(',', ':')), file=f)
                counts['drafts'] += 1
                counts['decisions'] += len(ids)
    save(out/'sealed.json', dict(files={p.name: sha(p) for p in out.iterdir()},
                                 counts=counts, recovered=verified))
    print('Reconstructed:', sha(out/'sealed.json'), dict(counts), dict(verified))


if __name__ == '__main__':
    assert __debug__
    recover(*map(Path, sys.argv[1:]))
