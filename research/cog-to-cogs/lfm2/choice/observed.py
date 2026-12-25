"""Replay the 745 complete observations alone, including the actual word matcher.

Read just the three controls and thirteen complete recoveries preceding
the context failure. Row 6734 has no vote here. The separate four-case
certificate tests the consequence of every possible additional vote.
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_choice as check
import preference as net

BOUNDS = HERE/'bounds'


def recorded(failed, recovery):
    import learn_choice as run
    import recover
    design = check.load(BOUNDS/'design.json')
    assert check.sha(failed/'freeze.json') == design['initial'] == recover.FAILED
    assert check.sha(recovery/'recovery.json') == design['recovery']
    lock = run.verify(failed, 'freeze.json')
    receipt = check.load(recovery/'recovery.json')
    assert all(check.sha(failed/name) == h for name, h in receipt['previous'].items())
    assert all(check.sha(run.SRC/name) == h for name, h in lock['lock']['sources'].items())
    prompts = {i: p for i, _, _, p in check.lines(failed/'input')}
    done = {}
    for k, h in enumerate(recover.PARTIAL):
        name = failed/f'worker{k}.jsonl'
        assert check.sha(name) == h
        done.update(check.lines(name))
    assert len(done) == 732
    missing = [i for i in prompts if i not in done]
    assert missing == receipt['missing'] and missing[0] == 6734
    assert receipt['controls'] == list(prompts)[:3]
    table = run.src.vocab()
    with (recovery/'steps').open('rb') as f:
        for i in receipt['controls'] + missing[1:]:
            seq = []
            while True:
                j, pos, new, old, end = map(int, next(f).split())
                assert i == j and pos == len(prompts[i])+len(seq) and new == old
                assert table[new][0] == end
                seq.append(new)
                if end:
                    break
            assert done.setdefault(i, seq) == seq
    assert len(done) == 745 and set(prompts) - set(done) == {6734}
    return dict(sorted(done.items()))


def completed():
    import learn_choice as run
    ids = recorded(run.B/'lfm2-train-01', run.B/'lfm2-train-02')
    rows, flags, counts = run.src.school()
    width = check.load(BOUNDS/'design.json')['width']
    matcher = run.circuits(width)[0]
    table = run.src.vocab()
    tape = check.lines(BOUNDS/'withheld.jsonl')
    total = 0
    for row, flag, (pair, ends) in zip(tape, flags, run.src.candidates(rows, 'train'), strict=True):
        assert row[:6] == flag and row[1:3] == ends and row[8:] == list(map(len, pair))
        i = row[0]
        if i in ids:
            found, n, invalid = run.signal(pair, ids[i], table, matcher)
            assert not invalid and found == row[6:8] and row[5]
            total += n
        else:
            assert row[6:8] == [None, None] and (not row[5] or i == 6734)
    assert counts['requested'] == len(ids)+1
    return dict(ids=check.serialized(ids), drafts=len(ids), words=total,
                native_steps=sum(map(len, ids.values())), gate=run.src.request().size(),
                matcher=matcher.size())


def verify(record):
    assert record['program'] == check.sha(Path(__file__))
    assert record['committed'] == check.sha(BOUNDS/'committed.json')
    tape = check.lines(BOUNDS/'withheld.jsonl')
    omitted = [r for r in tape if r[5] and r[6] is None]
    assert len(omitted) == 1 and omitted[0][0] == 6734
    data = [r for r in tape if r[0] != 6734]
    trained = net.fit(data)
    assert record['trained'] == check.serialized(trained)
    assert record['counts'] == trained['counts'] and record['choices'] == trained['learned']
    for k, n in net.BANKS.items():
        pairs = [(check.addresses(*r[6:])[k], r[4]) for r in data if r[5]]
        assert len(pairs) == record['observed']['drafts'] == 745
        best = check.sweep(pairs, n)
        assert best['counts'] == trained['counts'][k] and best['policy'] == trained['learned'][k]
        assert all(case['controls'][k]['training']['policy'] == best['policy']
                   for case in check.load(BOUNDS/'results.json')['cases'])
    print('745 completed drafts only:', trained['counts'])
    print('All four policies identical with the incomplete observation omitted.')


if __name__ == '__main__':
    assert __debug__
    if len(sys.argv) == 3 and sys.argv[1] == 'record':
        observations = completed()
        model = net.fit([r for r in check.lines(BOUNDS/'withheld.jsonl') if r[0] != 6734])
        result = dict(program=check.sha(Path(__file__)), committed=check.sha(BOUNDS/'committed.json'),
                      observed=observations, counts=model['counts'], choices=model['learned'],
                      trained=check.serialized(model))
        with Path(sys.argv[2]).open('x') as f:
            print(json.dumps(result, indent=2, sort_keys=True), file=f)
    else:
        assert len(sys.argv) == 1
        result = check.load(BOUNDS/'observed.json')
    verify(result)
