"""Produce the learning tape, freeze the tables, then commit every validation action."""
from collections import Counter
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preference as net
import collect as src
from whole import circuits
from collect import B, PREV, QA, SRC, get, save, sha


def lock():
    paths = [HERE / k for k in ('PLAN.md', 'collect.py', 'natural.c', 'recover.py', 'learn_choice.py',
                                'preference.py', 'score_choice.py', 'check_choice.py', 'finite.py')]
    paths.extend([SRC / 'generation/pulse.py', PREV / 'whole.py'])
    return {k.name: sha(k) for k in paths}


def verify(directory, name):
    receipt = get(directory / name)
    assert all(sha(directory / k) == h for k, h in receipt['files'].items())
    return receipt


def signal(pair, ids, table, matcher):
    """One lane per reader. The output remembers any whole contiguous occurrence."""
    assert ids[-1] == 7 and [k for k in ids if table[k][0]] == [7]
    try:
        text = b''.join(table[k][1] for k in ids[:-1]).decode()
    except UnicodeDecodeError:
        return [0, 0], 0, True
    obs = src.build.tokens(text)
    n = (matcher.inputs-1)//3
    assert all(0 < len(c) <= n for c in pair)
    tail = [0]*n
    postings = {}
    for lane, words in enumerate(pair):
        tail[len(words)-1] |= 1 << lane
        for j, w in enumerate(words):
            postings.setdefault(w, [0]*n)[j] |= 1 << lane
    blank = [0]*n
    state = (0,)*(n+1)
    for word in obs:
        state = matcher.run((*state[:-1], *postings.get(word, blank), *tail, state[-1]), 3)
    found = [state[-1] & 1, state[-1] >> 1]
    for cand, flag in zip(pair, found, strict=True):
        assert flag == any(obs[j:j+len(cand)] == cand for j in range(len(obs)-len(cand)+1))
    return found, len(obs), False


def learning_tape(capture):
    seal = verify(capture, 'sealed.json')
    freeze = verify(capture, 'freeze.json')
    assert all(sha(SRC / k) == h for k, h in freeze['lock']['sources'].items())
    assert freeze['lock']['prior'] == sha(HERE.parent / 'archive/evidence.json') == sha(PREV / 'evidence.json')
    rows, flags, counts = src.school()
    assert flags == get(capture / 'feedback.json') and counts == freeze['counts']
    ids = {}
    for k in range(freeze['workers']):
        for i, seq in map(json.loads, (capture / f'worker{k}.jsonl').read_bytes().splitlines()):
            assert i not in ids
            ids[i] = seq
    assert len(ids) == seal['counts']['drafts'] == counts['requested']
    assert sum(map(len, ids.values())) == seal['counts']['decisions']
    pairs = list(src.candidates(rows, 'train'))
    width = max(len(z) for pair, _ in pairs for z in pair)
    matcher = circuits(width)[0]
    table = src.vocab()
    tape = []
    stats = Counter()
    for (pair, ended), record in zip(pairs, flags, strict=True):
        index = record[0]
        assert ended == record[1:3] and (index in ids) == record[5]
        match = [None, None]
        if index in ids:
            match, n, invalid = signal(pair, ids[index], table, matcher)
            stats['invalid_utf8'] += invalid
            stats['observed_words'] += n
        tape.append([*record, *match, *map(len, pair)])
    assert stats['invalid_utf8'] == seal['counts'].get('invalid_utf8', 0)
    info = dict(shapes=matcher.size(), width=width, request=freeze['gate'], training=counts,
                recorded=seal['counts'], extra=stats, parent=sha(capture / 'sealed.json'))
    if 'recovered' in seal:
        receipt = get(capture / 'recovery.json')
        assert all(sha(HERE / k) == h for k, h in receipt['code'].items())
        assert all(sha(capture / k) == h for k, h in receipt['previous'].items()
                   if k in ('feedback.json', 'input', 'freeze.json', 'token.log'))
        verified = Counter()
        prompts = {i: len(p) for i, a, b, p in map(json.loads, (capture / 'input').read_bytes().splitlines())}
        by_id = {}
        for row in (capture / 'steps').read_bytes().splitlines():
            i, pos, token, old, end = map(int, row.split())
            seq = by_id.setdefault(i, [])
            assert len(seq)+prompts[i] == pos and old == (token if pos <= 3072 else -1)
            assert end == table[token][0]
            seq.append(token)
            verified['shared_steps'] += old == token
            verified['additional_steps'] += old == -1
        assert set(by_id) == set(receipt['controls'] + receipt['missing'])
        assert all(ids[i] == path for i, path in by_id.items())
        verified['old_controls'] = len(receipt['controls'])
        verified['recovered'] = len(receipt['missing'])
        verified['long_steps'] = len(by_id[receipt['missing'][0]])
        assert verified == seal['recovered']
        info.update(recovery=verified, first_capture=receipt['previous']['freeze.json'],
                    recovery_hash=sha(capture / 'recovery.json'))
    return tape, info


def write_rows(path, rows):
    with path.open('x') as f:
        for row in rows:
            print(json.dumps(row, separators=(',', ':')), file=f)


def train(capture, out):
    programs = lock()
    arithmetic = net.verify()
    tape, meta = learning_tape(capture)
    out.mkdir()
    write_rows(out / 'train.jsonl', tape)
    save(out / 'design.json', dict(sources=programs, arithmetic=arithmetic, **meta))
    model = net.fit(tape)
    assert lock() == programs
    save(out / 'tables.json', model)
    save(out / 'trained.json', dict(files={p.name: sha(p) for p in out.iterdir()}))
    print('Frozen', sha(out / 'trained.json'), 'training counts', model['counts'])
    print('Choices', model['learned'])


def observations(out):
    verify(out, 'trained.json')
    assert lock() == get(out / 'design.json')['sources']
    # No answer column or graded replies. The ordinary raw draft of each
    # validation question was generated before this experiment.
    old = get(HERE.parent / 'archive/evidence.json')
    for location in (QA, PREV / 'whole-01'):
        assert sha(location / 'sealed.json') == old['summaries'][location.name+'/sealed.json']
        verify(location, 'sealed.json')
    assert sha(PREV / 'whole-01/outputs.json') == old['summaries']['whole-01/outputs.json']
    raw = list(map(json.loads, (QA / 'raw').read_bytes().splitlines()))
    matrix = get(PREV / 'whole-01/outputs.json')
    rows = src.build.dataset(B, 'validation', answers=False)
    training = {x['story'] for x in src.build.dataset(B, 'train', answers=False)}
    matcher = circuits(get(out / 'design.json')['width'])[0]
    table = src.vocab()
    live = []
    for i, (row, entry, (pair, ended), choices) in enumerate(zip(
            rows, raw, src.candidates(rows, 'free'), matrix, strict=True)):
        assert 'answers' not in row and entry[0] == i and ended == [1, 1]
        ids = [s[1] for s in entry[2]['full']]
        found, _, invalid = signal(pair, ids, table, matcher)
        assert not invalid and found == [(v >> i) & 1 for v in choices[:2]]
        live.append([i, *found, *map(len, pair), row['story'] not in training, row['source']])
    assert len(live) == 500
    return live, matrix


def predict(out):
    rows, matrix = observations(out)
    model = get(out / 'tables.json')
    actions = net.decide([model['learned'], *model['shifted'], model['reversed']],
                         [r[1:5] for r in rows])
    cross = list(net.shifted_drafts(model['learned'], matrix, [r[3:5] for r in rows]))
    assert all((x[k] & 1) == (y[k] & 1) for x, y in zip(actions, cross, strict=True) for k in x)
    write_rows(out / 'validation.jsonl', rows)
    save(out / 'decisions.json', dict(actions=actions, cross=cross))
    assert lock() == get(out / 'design.json')['sources']
    verify(out, 'trained.json')
    save(out / 'committed.json', dict(files={p.name: sha(p) for p in out.iterdir()}))
    print('Sealed choices', sha(out / 'committed.json'), len(rows), 'validation first turns')


if __name__ == '__main__':
    assert __debug__
    if sys.argv[1] == 'train':
        train(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == 'predict':
        predict(Path(sys.argv[2]))
    else:
        sys.exit('learn_choice.py train CAPTURE NEW_RUN | predict RUN')
