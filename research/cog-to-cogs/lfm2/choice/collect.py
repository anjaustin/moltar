"""Acquire training observations for the exact-reward difference experiment."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
B = SRC.parents[1] / 'build/cog-to-cogs'
PREV = B / 'lfm2-reader-01'
QA = PREV / 'coqa-first-01'
DIRECT = B / 'direct-02'
sys.path.insert(0, str(SRC / 'generation'))
from pulse import Circuit, bits
sys.path.insert(0, str(PREV))
from first_qa import GEN, get, save, sha, prompt, vocab, verify, w
from score_direct import ABSENT, normalize, replies

build = w.A.build


def request():
    c = Circuit(4)
    l, r, a, b = c.pins
    c.outputs = (c.AND(c.AND(l, r), c.XOR(a, b)),)
    for i in range(16):
        pins = bits(i, 4)
        assert c.run(pins) == c.literal(pins) == (int(all(pins[:2]) and pins[2] != pins[3]),)
    return c


def pins(lab):
    old = get(HERE.parent / 'archive/evidence.json')
    assert sha(PREV / 'evidence.json') == sha(HERE.parent / 'archive/evidence.json')
    assert all(sha(PREV / k) == h for k, h in old['sources'].items())
    assert all(sha(SRC / k) == h for k, h in old['standalone'].items())
    base = verify(PREV / 'run')
    assert sha(lab / GEN) == base['models'][GEN] == old['models'][GEN]
    assert all(sha(lab / 'native-build/bin' / k) == h for k, h in base['libs'].items())
    src = get(QA / 'freeze.json')['sources']
    assert all(sha(k) == h for k, h in src.items())
    assert all(sha(QA / k) == h for k, h in get(QA / 'sealed.json')['files'].items())
    sim = SRC / 'integration/dialogue/direct'
    report = get(sim / 'aligned-results.json')
    proof = get(DIRECT / 'cells/matched.json')
    assert sha(DIRECT / 'trained.json') == proof['trained'] == report['frozen']['trained']
    assert get(DIRECT / 'trained.json') == report['inputs']
    for part in ('train', 'free'):
        for name in ('full.bin', 'answer.bin'):
            k = part + '/' + name
            files = report['files'] if part == 'free' else report['inputs']['files']
            assert sha(DIRECT / 'cells' / k) == sha(DIRECT / k) == files[name] == proof['files'][k]
    sources = [HERE / 'PLAN.md', Path(__file__), SRC / 'generation/pulse.py',
               sim / 'score_direct.py', sim.parent / 'metrics.py', sim.parent / 'build.py',
               SRC / 'verification/pieces.py', SRC / 'binding/read.c', sim / 'aligned-results.json']
    return dict(sources={str(k.relative_to(SRC)): sha(k) for k in sources},
                prior=sha(PREV / 'evidence.json'), model=sha(lab / GEN), libraries=base['libs'],
                dataset=build.REV, split=build.FILES['train'][1], training=proof['trained'],
                pack=sha(QA / 'pack'), step=sha(PREV / 'step'), validation=sha(QA / 'sealed.json'))


def candidates(rows, part):
    streams = [replies(DIRECT / 'cells' / part / k) for k in ('full.bin', 'answer.bin')]
    for row in rows:
        pair = [next(s) for s in streams]
        assert all(z[-1] for z in pair)
        yield [z[-1] for z in pair], [int(z[2] == ABSENT) for z in pair]
        for _ in row['questions'][1:]:
            for s in streams:
                next(s)
    assert all(next(s, None) is None for s in streams)


def school():
    rows = build.dataset(B, 'train')
    gate = request()
    flags = []
    counts = Counter()
    for i, (x, (pair, ended)) in enumerate(zip(rows, candidates(rows, 'train'), strict=True)):
        answer = normalize(x['answers']['input_text'][0])
        grades = [int(done and normalize(' '.join(a)) == answer) for a, done in zip(pair, ended)]
        take, = gate.run((*ended, *grades))
        counts['questions'] += 1
        counts['cycled'] += not all(ended)
        counts['reward_' + ''.join(map(str, grades))] += 1
        counts['requested'] += take
        flags.append([i, *ended, *grades, take])
    assert counts == dict(questions=7199, cycled=127, reward_00=6058, reward_01=341,
                          reward_10=411, reward_11=389, requested=746)
    return rows, flags, counts


def pack(out, lab, rows, flags, table):
    records = bytearray()
    for i, *_, take in flags:
        if take:
            records += struct.pack('<I', i)
            for text in (rows[i]['story'], rows[i]['questions'][0]):
                raw = text.encode()
                records += struct.pack('<I', len(raw)) + raw
    with (out / 'input').open('xb') as f, (out / 'token.log').open('xb') as log:
        subprocess.run([QA / 'pack', lab / GEN], input=records, stdout=f, stderr=log, check=True)
    prompts = {}
    for i, a, b, ids in map(json.loads, (out / 'input').read_bytes().splitlines()):
        row = rows[i]
        target = prompt(dict(question=row['questions'][0], docs=[row['story']]),
                        dict(passage_ids=[0], history_ids=[]))
        assert ids[0] == 1 and b''.join(table[k][1] for k in ids[1:]) == target
        assert b''.join(table[k][1] for k in ids[a:b]) == row['story'].encode()
        assert i not in prompts and len(ids) < 3072
        prompts[i] = ids
    assert list(prompts) == [i for i, *_, take in flags if take]
    return prompts


def collect(out, lab, workers):
    before = pins(lab)
    rows, flags, counts = school()
    table = vocab()
    out.mkdir()
    save(out / 'feedback.json', flags)
    prompts = pack(out, lab, rows, flags, table)
    # The ungraded full-control path has the native token and the emitted ID.
    control = list(map(json.loads, (QA / 'input').read_bytes().splitlines()))
    raw = list(map(json.loads, (QA / 'raw').read_bytes().splitlines()))
    assert len(control) == len(raw) == 500
    cases = list(prompts.items())
    freeze = dict(lock=before, counts=counts, workers=workers, gate=request().size(),
                  files={p.name: sha(p) for p in out.iterdir()})
    save(out / 'freeze.json', freeze)
    print('Training request seal', sha(out / 'freeze.json'), dict(counts), flush=True)

    def batch(k):
        local = Counter()
        env = dict(os.environ, LLAMA_ARG_N_GPU_LAYERS='0')
        with (out / f'worker{k}.jsonl').open('x') as log, (out / f'worker{k}.log').open('xb') as err, \
                subprocess.Popen([PREV / 'step', lab / GEN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=err, text=True, env=env) as cpu:
            def draft(ids):
                seq = []
                while True:
                    print(len(ids), len(seq), *ids, *seq, file=cpu.stdin, flush=True)
                    token, end, _ = map(int, cpu.stdout.readline().split())
                    assert bool(end) == bool(table[token][0])
                    seq.append(token)
                    if end:
                        assert token == 7
                        return seq

            for j in (k, len(raw)-1-k):
                ids = draft(control[j][-1])
                assert raw[j][0] == j and ids == [v[1] for v in raw[j][2]['full']]
                local['controls'] += 1
                local['control_tokens'] += len(ids)
            for i, p in cases[k::workers]:
                ids = draft(p)
                text = b''.join(table[t][1] for t in ids[:-1])
                try:
                    text.decode()
                except UnicodeDecodeError:
                    local['invalid_utf8'] += 1
                print(json.dumps([i, ids], separators=(',', ':')), file=log, flush=True)
                local['drafts'] += 1
                local['decisions'] += len(ids)
            cpu.stdin.close()
            assert cpu.wait() == 0
        return local

    with ThreadPoolExecutor(workers) as pool:
        totals = sum(pool.map(batch, range(workers)), Counter())
    assert totals['drafts'] == counts['requested'] and totals['controls'] == workers * 2
    assert before == pins(lab) and get(out / 'freeze.json') == freeze
    assert all(sha(out / k) == h for k, h in freeze['files'].items())
    save(out / 'sealed.json', dict(files={p.name: sha(p) for p in out.iterdir()}, counts=totals))
    print('Draft seal', sha(out / 'sealed.json'), dict(totals))


if __name__ == '__main__':
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('lab', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    collect(args.out, args.lab, args.workers)
