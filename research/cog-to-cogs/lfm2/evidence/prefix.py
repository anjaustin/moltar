"""Fit a separate copy of the incumbent on the prefix for arbitration lessons."""
from pathlib import Path
import sys
import subprocess
import struct
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from acquire import CUT, B, src, old, audit, capture, save, sha, load
from learn_direct import fields


def reader_inputs(root, data):
    # Re-present only the first block. Require byte equality (apart from
    # turn count) with the original training input right up to the split.
    turns = sum(len(row['questions']) for row in data[:CUT])
    original = load(src.DIRECT/'trained.json')
    assert sha(src.DIRECT/'trained.json') == load(capture.CELLS/'matched.json')['trained']
    for arm in ('full', 'answer'):
        name = arm+'.tape'
        with (root/name).open('xb') as f:
            src.build.write(f, [turns])
            for row in data[:CUT]:
                src.build.send(f, audit.units(row['story']))
                for q, offsets, a in zip(row['questions'], fields(row['story'],row['answers']),
                                         row['answers']['input_text'], strict=True):
                    src.build.write(f, [1])
                    src.build.send(f, audit.units(q))
                    if arm == 'full':
                        src.build.write(f, offsets)
                    src.build.send(f, audit.units(a))
                src.build.write(f, [0])
        assert sha(src.DIRECT/'train'/name) == original['files'][name]
        assert (src.DIRECT/'train'/name).read_bytes()[4:].startswith((root/name).read_bytes()[4:])
    with (root/'questions').open('xb') as f:
        src.build.write(f, [len(data)-CUT])
        for row in data[CUT:]:
            src.build.send(f, audit.units(row['story']))
            src.build.write(f, [1])
            src.build.send(f, audit.units(row['questions'][0]))
            src.build.write(f, [0])
    return turns


def reader(root, arm):
    program = capture.CELLS/'reader'
    subprocess.run([program, 'train', root/(arm+'.tape'), root/arm, arm, '-'], check=True)
    for suffix in ('.bin', '.credit'):
        name = arm+suffix
        assert (capture.CELLS/'train'/name).read_bytes().startswith((root/name).read_bytes())
    subprocess.run([program, 'free', root/'questions', root/('prior-'+arm), arm,
                    root/(arm+'.model')], check=True)


def preference_and_phrase(root, data):
    prior = audit.rows(audit.CHOICE/'withheld.jsonl')[:CUT]
    assert [r[0] for r in prior] == list(range(CUT))
    policy = old.previous.net.fit(prior)
    drafts = {i: seq for i,seq in sorted(audit.observations().items()) if i < CUT}
    assert list(drafts) == [r[0] for r in prior if r[5]]
    table = audit.native()
    bank = old.net.Bank(len(drafts))
    log = iter(audit.rows(audit.RECORD/'training.jsonl'))
    for i, seq in drafts.items():
        row = data[i]
        pool = old.net.Pool(*old.inputs(row), audit.units(audit.decode(seq, table)))
        bank.step(pool, lambda: audit.units(row['answers']['input_text'][0]))
        k, _, event = next(log)
        assert i == k and event['intact'] == bank.trace[-1]
    weights, scalar = bank.freeze()
    assert all(scalar[x] == y for x,y in weights.items())
    old.write_rows(root/'prior.weights', sorted((repr(k),v) for k,v in weights.items() if v))
    return dict(drafts=len(drafts), choices=policy['learned'], counts=policy['counts'])


def build(root):
    lock = capture.integrity()
    data = audit.coqa('train')
    root.mkdir()
    turns = reader_inputs(root, data)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(reader, root, arm) for arm in ('full','answer')]
        preferences = preference_and_phrase(root, data)
        for job in jobs:
            job.result()
    counts = {}
    for arm in ('full','answer'):
        replies = list(audit.reader(root/('prior-'+arm+'.bin')))
        assert len(replies) == len(data)-CUT
        counts[arm] = sum(1-end for _,end in replies)
    assert lock == capture.integrity()
    save(root/'prefix.json', dict(plan=sha(HERE/'PLAN.md'), code=sha(Path(__file__)), source=lock,
        cut=CUT, turns=turns, cycles=counts, **preferences, files={p.name: sha(p) for p in root.iterdir()}))
    print('Verified both prefix readers:', turns, 'turns;', preferences['drafts'], 'interval lessons;',
          'cycles', counts, 'seal', sha(root/'prefix.json'))


if __name__ == '__main__':
    assert __debug__
    build(Path(sys.argv[1]))
