"""Acquire untouched AddOneSent inputs. The generator and readers never receive answers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'interval'))
import learn_interval as old
import recover
from learn_interval import B, load, lines, save, sha, src, write_rows

REV = '0eb158aad5fd6cf738033016948d2fd7d30bed8a'
URL = ('https://huggingface.co/datasets/stanfordnlp/squad_adversarial/resolve/'
       + REV + '/AddOneSent/squad_adversarial-validation.parquet')
DATA = B/'lfm2-red-addone.parquet'
HASH = '017fd323d1fa0ceaf17899fcc019b14bd6cca88e28a7285cc664a2b21c3a9072'
CELLS = src.DIRECT/'cells'
BASE = B/'lfm2-interval-01'
RECORD = old.HERE/'record'
TRAIN = '10f7b3f5666f188ffe5d3d02bf6b494e6cd6ac380516523950bd01af80633584'


def data():
    import pyarrow.parquet as pq
    if not DATA.exists():
        with urlopen(URL, timeout=90) as response:
            blob = response.read()
        assert hashlib.sha256(blob).hexdigest() == HASH
        with DATA.open('xb') as f:
            f.write(blob)
    assert sha(DATA) == HASH
    items = pq.read_table(DATA, columns=['id', 'title', 'context', 'question']).to_pylist()
    index = {row['id']: i for i, row in enumerate(items)}
    assert len(items) == len(index) == 1787
    pairs = {}
    for j, item in enumerate(items):
        assert 'answers' not in item and item['question'] and item['context']
        if '-' in item['id']:
            i = index[item['id'].split('-')[0]]
            assert i < j and i not in pairs and items[i]['question'] == item['question']
            assert items[i]['title'] == item['title']
            assert item['context'].startswith(items[i]['context']) and item['context'] != items[i]['context']
            pairs[i] = j
    assert len(pairs) == 787 and not (set(pairs) & set(pairs.values()))
    return items, pairs


def integrity():
    assert old.sources() == load(RECORD/'design.json')['sources']
    assert sha(RECORD/'results.json') == '360ada51cf00956011bf7f8dd6c49919a14b6337a529dd321bbc19f7109d5b29'
    assert sha(BASE/'trained.json') == sha(RECORD/'trained.json') == TRAIN
    old.previous.verify(BASE, 'trained.json')
    assert sha(CELLS/'matched.json') == 'f65dfc3c8434d9b4bb7360594899f0c738ceccee04e80a2ac3d1f777b562c8a7'
    pins = load(CELLS/'matched.json')['files']
    for k in ('reader', 'train/full.model', 'train/answer.model'):
        assert sha(CELLS/k) == pins[k]
    return dict(program=sha(Path(__file__)), plan=sha(HERE/'PLAN.md'), dataset=sha(DATA), revision=REV,
                trained=TRAIN, readers=sha(CELLS/'matched.json'), cpu=sha(recover.HERE/'natural.c'))


def setup(out, lab):
    items, pairs = data()
    before = integrity()
    assert before['dataset'] == HASH
    native = src.pins(lab)
    assert native == load(B/'lfm2-train-01/freeze.json')['lock']
    out.mkdir()
    write_rows(out/'pairs.jsonl', sorted(pairs.items()))
    rows = [dict(story=r['context'], questions=[r['question']]) for r in items]
    prompts = src.pack(out, lab, rows, [[i, 1] for i in range(len(items))], src.vocab())
    with (out/'questions.tape').open('xb') as f:
        src.build.write(f, [len(items)])
        for row in rows:
            src.build.send(f, src.build.tokens(row['story']))
            src.build.write(f, [1])
            src.build.send(f, src.build.tokens(row['questions'][0]))
            src.build.write(f, [0])
    for arm in ('full', 'answer'):
        subprocess.run([CELLS/'reader', 'free', out/'questions.tape', out/arm, arm,
                        CELLS/'train'/f'{arm}.model'], check=True)
    binary = recover.compile_cpu(out, lab)
    assert before == integrity()
    save(out/'setup.json', dict(locks=before, generator=native['model'], step=native['step'],
            full_context=binary, rows=len(rows), pairs=len(pairs), max_prompt=max(map(len,prompts.values())),
            files={p.name: sha(p) for p in out.iterdir()}))
    print('Prepared', sha(out/'setup.json'), 'rows', len(rows), 'pairs', len(pairs),
          'longest native prompt', max(map(len, prompts.values())), flush=True)


def drafts(out, lab):
    original = old.previous.verify(out, 'setup.json')
    assert integrity() == original['locks']
    assert src.pins(lab) == load(B/'lfm2-train-01/freeze.json')['lock']
    prompts = [row[-1] for row in lines(out/'input')]
    table = src.vocab()
    controls = lines(src.QA/'input')
    grades_free = lines(src.QA/'raw')
    env = dict(os.environ, LLAMA_ARG_N_GPU_LAYERS='0')
    workers = 3

    def worker(w):
        with (out/f'cpu{w}.log').open('xb') as err, (out/f'cpu{w}.jsonl').open('x') as f, \
                subprocess.Popen([src.PREV/'step', lab/src.GEN], env=env, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=err, text=True) as p:
            def run(prefix):
                seq = []
                while True:
                    print(len(prefix), len(seq), *prefix, *seq, file=p.stdin, flush=True)
                    y, end, _ = map(int, p.stdout.readline().split())
                    assert table[y][0] == end
                    seq.append(y)
                    if end:
                        assert y == 7
                        return seq
                    # The diagnostic host accepts only a prefix fitting
                    # its context. Continue these in the full model below.
                    if len(seq)+len(prefix) > 3072:
                        return seq
            for i in (w, len(controls)-w-1):
                assert run(controls[i][-1]) == [r[1] for r in grades_free[i][2]['full']]
            for i in range(w, len(prompts), workers):
                seq = run(prompts[i])
                print(json.dumps([i, seq], separators=(',', ':')), file=f, flush=True)
            p.stdin.close()
            assert p.wait() == 0

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(worker, range(workers)))
    rows = {i: seq for w in range(workers) for i, seq in lines(out/f'cpu{w}.jsonl')}
    assert sorted(rows) == list(range(len(prompts)))
    extended = sorted(i for i, seq in rows.items() if seq[-1] != 7)
    print('Native endings', len(rows)-len(extended), 'requiring full context', extended, flush=True)
    for i in extended:
        prefix = prompts[i]
        assert len(prefix)+len(rows[i]) == 3073
        msg = ' '.join(map(str, (i, len(prefix), *prefix)))+'\n'
        with (out/f'long-{i}.log').open('xb') as err, (out/f'long-{i}.steps').open('xb') as f:
            job = subprocess.run([out/'native', lab/src.GEN], input=msg.encode(), stdout=f,
                                 stderr=err, env=env)
        seq = []
        for line in (out/f'long-{i}.steps').read_bytes().splitlines():
            j, pos, y, prev, end = map(int, line.split())
            assert j == i and pos == len(prefix)+len(seq) and end == table[y][0]
            assert prev == (y if pos <= 3072 else -1)
            seq.append(y)
        assert seq[:len(rows[i])] == rows[i]
        rows[i] = seq if job.returncode == 0 and seq[-1] == 7 else []
    assert original == old.previous.verify(out, 'setup.json') and integrity() == original['locks']
    assert src.pins(lab) == load(B/'lfm2-train-01/freeze.json')['lock']
    assert all(not seq or [y for y in seq if table[y][0]] == [7] == [seq[-1]] for seq in rows.values())
    write_rows(out/'drafts.jsonl', sorted(rows.items()))
    info = dict(requested=len(rows), ended=sum(bool(x) for x in rows.values()),
                controls=2*workers, full_context=extended, decisions=sum(map(len,rows.values())))
    save(out/'sealed.json', dict(files={p.name: sha(p) for p in out.iterdir()}, counts=info))
    print('Generation seal', sha(out/'sealed.json'), info)


if __name__ == '__main__':
    assert __debug__
    {'setup': setup, 'drafts': drafts}[sys.argv[1]](*map(Path, sys.argv[2:]))
