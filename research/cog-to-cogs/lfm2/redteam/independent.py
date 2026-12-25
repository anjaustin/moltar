"""Stand-alone scalar reconstruction. Imports no model, scorer or project code."""
from collections import Counter, defaultdict
from pathlib import Path
from math import fsum
import hashlib
import json
import re
import string
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
B = ROOT/'build/cog-to-cogs'
LFM = B/'lfm2-reader-01'
RECORD = HERE.parent/'interval/record'
CHOICE = HERE.parent/'choice/bounds'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def save(p, obj):
    with p.open('x') as f:
        print(json.dumps(obj, indent=2, sort_keys=True), file=f)


def units(text):
    return tuple(re.findall(r'\w+|[^\s\w]', text.lower()))


def clean(text):
    words = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(?:the|an|a)\b', ' ', words).split())


def score(text, answer):
    predicted, expected = clean(text), clean(answer)
    a, b = predicted.split(), expected.split()
    if not a or not b:
        return int(a == b), float(a == b)
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    return int(predicted == expected), (2*common)/(len(a)+len(b))


def native():
    assert sha(LFM/'pieces.txt') == 'a2e7aafa3d7577eb5467f45391b01dd52995aa3065ebe7e574d4f82de86abf26'
    table = {}
    for line in (LFM/'pieces.txt').read_text().splitlines():
        k, end, blob = line.split(' ')
        table[int(k)] = int(end), bytes.fromhex(blob)
    return table


def decode(ids, table):
    assert ids[-1] == 7 and [i for i in ids if table[i][0]] == [7]
    return b''.join(table[i][1] for i in ids[:-1]).decode()


def reader(path):
    with path.open('rb') as f:
        def integer(n=4):
            data = f.read(n)
            assert len(data) == n
            return int.from_bytes(data, 'little')

        def block():
            n = integer(8)
            return struct.unpack('<%dI' % n, f.read(n*4))

        while f.peek(1):
            integer()
            memory, cycle = integer(), integer()
            positions = block()
            answer = tuple(''.join(chr(v-1) for v in block()) for _ in range(integer()))
            assert answer and (memory or len(answer) == len(positions))
            yield answer, int(cycle == 2**32-1)


def coqa(split, answers=True):
    import pyarrow.parquet as pq
    p = B/'coqa'/f'{split}-00000-of-00001.parquet'
    count, h = read(RECORD/'design.json')['dataset'][split]
    assert sha(p) == h
    raw = pq.read_table(p, columns=['story', 'questions', 'source']+(['answers'] if answers else [])).to_pylist()
    assert len(raw) == count
    return raw


def commitments(data, part):
    streams = []
    cells = B/'direct-02/cells'
    reference = read(cells/'matched.json')['files']
    for role in ('full', 'answer'):
        name = f'{part}/{role}.bin'
        assert sha(cells/name) == reference[name]
        streams.append(reader(cells/name))
    for row in data:
        yield [next(s) for s in streams]
        for _ in row['questions'][1:]:
            for stream in streams:
                next(stream)
    assert all(next(s, None) is None for s in streams)


def observations():
    a, b = B/'lfm2-train-01', B/'lfm2-train-02'
    info = read(b/'recovery.json')
    assert sha(b/'recovery.json') == read(CHOICE/'design.json')['recovery']
    replies = {}
    for w in range(3):
        name = f'worker{w}.jsonl'
        assert sha(a/name) == info['previous'][name]
        replies.update(rows(a/name))
    with (b/'steps').open() as f:
        for j in info['controls']+info['missing'][1:]:
            seq = []
            while True:
                i, _, t, u, end = map(int, next(f).split())
                assert i == j and t == u
                seq.append(t)
                if end:
                    break
            assert replies.setdefault(j, seq) == seq
    assert len(replies) == 745 and 6734 not in replies
    return replies


def available(draft, phrase):
    return any(draft[i:i+len(phrase)] == phrase for i in range(len(draft)-len(phrase)+1))


def spans(story, draft):
    """Form every interval and look up all starts of its first token."""
    location = defaultdict(list)
    for j, word in enumerate(story):
        location[word].append(j)
    for a, w in enumerate(draft):
        for b in range(a+1, len(draft)+1):
            x = draft[a:b]
            matches = [k for k in location[w] if story[k:k+len(x)] == x]
            if not matches:
                break
            before = {k for k in matches if a and k and story[k-1] == draft[a-1]}
            after = {k for k in matches if b < len(draft) and k+len(x) < len(story)
                     and story[k+len(x)] == draft[b]}
            yield a, b, (bool(before), bool(after), bool(set(matches)-before-after))


def kind(token):
    flags = 0
    for char in token or '':
        if char.isalpha():
            flags |= 1
        if char.isdigit():
            flags |= 2
        if not char.isalnum():
            flags |= 4
    return flags


def addresses(question, draft, entry):
    a, b, extension = entry
    phrase = draft[a:b]
    left, right = phrase[0], phrase[-1]
    prev = draft[a-1] if a else None
    nxt = draft[b] if b < len(draft) else None
    core, edges = (kind(left), kind(right)), (kind(prev), kind(nxt))
    start, tail, size = map(int.bit_length, (a, len(draft)-b, len(phrase)))
    member = tuple(v in question for v in (prev, left, right, nxt))
    seen = [v in question for v in phrase]
    counts = (seen.count(True).bit_length(), seen.count(False).bit_length())
    kinds = [kind(v) for v in phrase]
    form = (kinds.count(4).bit_length(), any(k & 2 for k in kinds))
    features = [left, right, prev, nxt, (prev, left), (right, nxt), core, edges,
                (core, edges), extension, (extension, size), (prev, nxt),
                start, tail, size, (start, size), (tail, size), member, counts, form,
                (member, extension), (member, size), (form, size), (counts, extension),
                (counts, form), (counts, size), (kind(left), member)]
    features.extend((question[0], v) for v in (left, right, prev, nxt, size, start, tail, core,
                                               edges, member, counts, extension, form))
    second = question[1] if len(question) > 1 else None
    features.extend((second, v) for v in (prev, left, size, core, counts, extension))
    features.extend([(kind(left), prev), (kind(right), nxt), (extension, form), (member, form)])
    assert len(features) == 50
    return list(enumerate(features))


def select(q, draft, candidates, bank):
    values = [sum(bank.get(k, 0) for k in addresses(q, draft, s)) for s in candidates]
    return values.index(max(values))


def fit(data, table):
    captures = observations()
    live, total, stats = Counter(), Counter(), Counter()
    tape = rows(CHOICE/'withheld.jsonl')
    training = iter(rows(RECORD/'training.jsonl'))
    joint = [[0, 0] for _ in range(12)]
    for i, (row, pair) in enumerate(zip(data, commitments(data, 'train'), strict=True)):
        text = row['answers']['input_text'][0]
        target = units(text)
        ended = [v for _, v in pair]
        correct = [end*score(' '.join(u), text)[0] for u, end in pair]
        ask = int(all(ended) and sum(correct) == 1)
        assert tape[i][:6] == [i, *ended, *correct, ask]
        assert bool(ask) == (i in captures or i == 6734)
        stats['requested'] += ask
        if i not in captures:
            continue
        draft = units(decode(captures[i], table))
        q = units(row['questions'][0])
        u, v = (z[0] for z in pair)
        l, r = available(draft, u), available(draft, v)
        assert tape[i][6:] == [l, r, len(u), len(v)]
        address = 3*(l+2*r)+(len(u) < len(v))+2*(len(v) < len(u))
        joint[address][correct[1]] += 1
        choices = list(spans(units(row['story']), draft))
        win = select(q, draft, choices, live)
        correct_indices = [k for k, (a, b, _) in enumerate(choices) if draft[a:b] == target]
        best = correct_indices[0] if correct_indices else None
        move = set()
        if correct_indices and win not in correct_indices:
            wanted = set(addresses(q, draft, choices[best]))
            got = set(addresses(q, draft, choices[win]))
            move = wanted ^ got
            live.update(wanted - got)
            live.subtract(got - wanted)
        total.update(live)
        j, source, log = next(training)
        assert i == j and source == row['source']
        assert log['intact'] == [len(choices), win, best, int(win in correct_indices), len(move)]
        stats['drafts'] += 1
        stats['updates'] += bool(move)
        stats['writes'] += len(move)
        stats['positions'] += len(choices)
    assert next(training, None) is None
    frozen = sorted((repr(k), w) for k, w in total.items() if w)
    block = ''.join(json.dumps(x, separators=(',', ':'))+'\n' for x in frozen)
    stats['nonzero'] = len(frozen)
    assert hashlib.sha256(block.encode()).hexdigest() == read(RECORD/'trained.json')['files']['intact.switch']
    assert joint == read(CHOICE/'observed.json')['counts']['joint']
    return total, [int(r > l) for l, r in joint], stats


def replay():
    assert sha(RECORD/'results.json') == '360ada51cf00956011bf7f8dd6c49919a14b6337a529dd321bbc19f7109d5b29'
    for k, digest in read(RECORD/'results.json')['files'].items():
        assert sha(RECORD/k) == digest
    data = coqa('train')
    table = native()
    bank, prefs, stats = fit(data, table)
    print('Independent training:', dict(stats), flush=True)
    qa = LFM/'coqa-first-01'
    assert sha(qa/'raw') == read(qa/'sealed.json')['files']['raw']
    assert sha(qa/'sealed.json') == read(RECORD/'design.json')['native']
    valid = coqa('validation')
    actions, marks = rows(RECORD/'actions.jsonl'), rows(RECORD/'grades.jsonl')
    raw = rows(qa/'raw')
    reports = []
    for i, (row, pair, record, action, grade) in enumerate(zip(
            valid, commitments(valid, 'free'), raw, actions, marks, strict=True)):
        assert record[0] == action[0] == grade[0] == i
        assert all(end for _, end in pair) and all(x[0] == x[1] for x in record[2]['full'])
        draft = units(decode([x[0] for x in record[2]['full']], table))
        question, doc = units(row['questions'][0]), units(row['story'])
        choices = list(spans(doc, draft))
        at = select(question, draft, choices, bank)
        a, b, _ = choices[at]
        left, right = (z[0] for z in pair)
        matches = [available(draft, w) for w in (left, right)]
        order = 0 if len(left) == len(right) else 1 if len(left) < len(right) else 2
        side = prefs[3*(matches[0]+2*matches[1])+order]
        gate = side if any(matches) else 2
        assert action[1][0] == side and action[2] == len(choices) and action[3][0] == [gate, [a,b]]
        outputs = (left, right, draft[a:b])
        target = row['answers']['input_text'][0]
        counts = [score(' '.join(u), target) for u in outputs]
        assert list(counts[2]) == grade[3][0]
        reports.append([i, side, gate, counts, [int(u == units(target)) for u in outputs]])
    for name, col in [('joint', 1), ('learned', 2)]:
        exact = sum(z[3][z[col]][0] for z in reports)
        mean = fsum(z[3][z[col]][1] for z in reports)/len(reports)
        baseline = read(RECORD/'results.json')['report']['groups']['all']['scores'][name]
        assert exact == baseline['exact'] and mean == baseline['f1']
    return stats, reports


if __name__ == '__main__':
    assert __debug__
    stats, reports = replay()
    for col in (1, 2):
        print('Exact, literal:', sum(z[3][z[col]][0] for z in reports), sum(z[4][z[col]] for z in reports))
    save(Path(sys.argv[1]), dict(code=sha(Path(__file__)), training=stats, scores=reports))
