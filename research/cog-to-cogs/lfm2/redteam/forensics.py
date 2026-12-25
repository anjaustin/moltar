"""Post-run checks. No dependency on the feature, switch or scoring programs."""
from collections import Counter, defaultdict
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import independent as a
from independent import B, read, rows, sha, save

QA = a.LFM/'coqa-first-01'
DIRECT = B/'direct-02'
SPLITS = ('coqa', 'external')


def prompts(path, items, table, training=False):
    records = rows(path)
    if not training:
        assert len(records) == len(items)
    for k, (index, begin, end, seq) in enumerate(records):
        item = items[index if training else k]
        story, question = item['story'], item['questions'][0]
        expected = ('<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. '
                    'Answer based on the provided reference information when available. '
                    'If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n'
                    '<|im_start|>user\nContext:\n'+story+'\n\nQuestion: '+question+
                    '\nAnswer using only the context. Be concise.<|im_end|>\n<|im_start|>assistant\n')
        assert seq[0] == 1 and b''.join(table[y][1] for y in seq[1:]) == expected.encode()
        assert b''.join(table[y][1] for y in seq[begin:end]) == story.encode()
    return len(records)


def tape(path, examples):
    """Exactly the questions and passages; no room left over for labels."""
    def text(s):
        for token in a.units(s):
            yield len(token)+1
            for ch in token:
                yield ord(ch)+1
        yield 0

    def words():
        yield sum(len(r['questions']) for r in examples)
        for item in examples:
            yield from text(item['story'])
            for q in item['questions']:
                yield 1
                yield from text(q)
            yield 0

    actual = struct.iter_unpack('<I', path.read_bytes())
    for (x,), y in zip(actual, words(), strict=True):
        assert x == y
    return sum(len(r['questions']) for r in examples)


def insertion(data, table):
    """A missing literal in MEM makes a training update impossible for any draft.

    Inserting a no-update lesson still adds one copy of the previous live
    votes to the snapshot sum. Recover that state from the lesson record.
    """
    index = 6734
    row = data[index]
    target = a.units(row['answers']['input_text'][0])
    assert target and not a.available(a.units(row['story']), target)
    live = Counter()
    traces = rows(a.RECORD/'training.jsonl')
    seqs = a.observations()
    before = 0
    for i, _, events in traces:
        if i >= index:
            break
        before += 1
        _, win, best, ok, changes = events['intact']
        if not changes:
            continue
        assert best is not None and not ok
        draft = a.units(a.decode(seqs[i], table))
        q = a.units(data[i]['questions'][0])
        options = list(a.spans(a.units(data[i]['story']), draft))
        live.update(a.addresses(q, draft, options[best]))
        live.subtract(a.addresses(q, draft, options[win]))
    return live, dict(index=index, prior=before, after=len(traces)-before,
                      literal_length=len(target), target_in_story=False,
                      nonzero_snapshot=sum(bool(x) for x in live.values()))


def resolve(doc, q, draft, pair, weights, extra, pref):
    options = list(a.spans(doc, draft))
    value, augmented = [], []
    for entry in options:
        keys = a.addresses(q, draft, entry)
        value.append(sum(weights[k] for k in keys))
        augmented.append(value[-1]+sum(extra[k] for k in keys))
    def winner(scores):
        return list(options[scores.index(max(scores))][:2]) if scores else None
    addr = winner(value)
    flag = [int(a.available(draft, w)) for w in pair]
    left, right = map(len, pair)
    side = pref[(flag[0]+2*flag[1])*3+(left < right)+2*(right < left)]
    gate = side if any(flag) or not addr else 2
    action = [[*flag, left, right, side], gate, addr]
    prediction = draft[slice(*addr)] if gate == 2 else pair[gate]
    return action, prediction, winner(augmented), options


def replay(panel, inputs, targets, weights, extra, preference, pairs):
    root = HERE/panel
    choices, grades = (rows(root/name) for name in ('decisions.jsonl', 'grades.jsonl'))
    suffix = {}
    identities = {}
    for i, j in pairs.items():
        doc = inputs[i][0]
        assert doc == inputs[j][0][:len(doc)] and targets[i] == targets[j]
        suffix[i] = suffix[j] = doc, inputs[j][0][len(doc):]
        identities[i] = identities[j] = {}

    def compare(i, tokens, mark):
        text = ' '.join(tokens)
        scores = [a.score(text, t) for t in targets[i]]
        literal = int(any(tokens == a.units(t) for t in targets[i]))
        norm = a.clean(text)
        ids = identities.setdefault(i, {})
        assert ids.setdefault(mark[0], norm) == norm
        assert (mark[0] == 0) == (not norm)
        old, added = suffix.get(i, ((), ()))
        exclusive = int(a.available(added, tokens) and not a.available(old, tokens))
        assert mark[1:] == [max(z[0] for z in scores), scores[0][0], literal, max(z[1] for z in scores), exclusive]

    result = Counter()
    changes = []

    def check_snapshot(i, action, alternate, draft, cell=None):
        _, branch, addr = action
        if alternate != addr:
            old = ' '.join(draft[slice(*addr)])
            new = ' '.join(draft[slice(*alternate)])
            was, now = (max(a.score(t, r)[0] for r in targets[i]) for t in (old, new))
            changes.append(dict(row=i, crossed=cell, route=branch, old=addr, new=alternate,
                                same=a.clean(old) == a.clean(new), before=was, after=now))

    meta = []
    for i, ((doc, q, draft, pair), (idx, signal, actions), (n, refs, available, marks)) in enumerate(
            zip(inputs, choices, grades, strict=True)):
        assert i == idx == n and refs == len(targets[i])
        action, text, alternate, spans = resolve(doc, q, draft, pair, weights, extra, preference)
        assert action == [signal, *actions[0]]
        for k, candidate in enumerate(pair):
            compare(i, candidate, marks[k])
        if action[2]:
            compare(i, draft[slice(*action[2])], marks[3])
        else:
            assert marks[3][0] == -1
        compare(i, text, marks[3 if action[1] == 2 else action[1]])
        gold = set(map(a.clean, targets[i]))
        assert available == any(a.clean(' '.join(draft[l:r])) in gold for l,r,_ in spans)
        result['positions'] += len(spans)
        result['aligned'] += 1
        check_snapshot(i, action, alternate, draft)
        meta.append(int(q == inputs[(i+1) % len(inputs)][1]))
    for (i, j, offers), (u, v, marks, _) in zip(rows(root/'cross.jsonl'), rows(root/'mixed.jsonl'), strict=True):
        assert i == u and j == v == pairs[i]
        for n, (record, mark) in enumerate(zip(offers, marks, strict=True)):
            doc = inputs[j if n & 2 else i][0]
            draft = inputs[j if n & 4 else i][2]
            pair = inputs[j if n & 1 else i][3]
            action, text, alternate, _ = resolve(doc, inputs[i][1], draft, pair, weights, extra, preference)
            assert action == record
            compare(i, text, mark)
            result['crossed'] += 1
            check_snapshot(i, action, alternate, draft, n)
    assert all(len(d) == len(set(d.values())) for d in identities.values())
    return dict(**result, insertion_changes=changes), meta


def capture(source):
    import pyarrow.parquet as pq
    private = read(source/'sealed.json')
    assert sha(source/'sealed.json') == read(HERE/'external/design.json')['upstream']
    assert all(sha(source/k) == h for k,h in private['files'].items())
    setup = read(source/'setup.json')
    assert sha(DIRECT/'cells/matched.json') == setup['locks']['readers']
    assert sha(DIRECT/'free/questions.tape') == read(DIRECT/'committed.json')['files']['questions.tape']
    assert sha(QA/'input') == read(QA/'sealed.json')['files']['input']
    first = B/'lfm2-train-01'
    assert sha(first/'input') == read(first/'freeze.json')['files']['input']
    train = a.coqa('train')
    validation = a.coqa('validation')
    table = a.native()
    weights, pref, stats = a.fit(train, table)
    assert stats == read(HERE/'replay.json')['training']
    extra, missing = insertion(train, table)
    dataset = B/'lfm2-red-addone.parquet'
    assert sha(dataset) == setup['locks']['dataset']
    external = pq.read_table(dataset).to_pylist()
    target = [r['answers']['text'] for r in external]
    names, index, pairs = {}, {}, {}
    topics = []
    labels = 0
    for k, item in enumerate(external):
        topics.append(names.setdefault(item['title'], len(names)))
        main, _, suffix = item['id'].partition('-')
        if suffix:
            i = index[main]
            assert i not in pairs and item['question'] == external[i]['question']
            assert item['context'].startswith(external[i]['context']) and topics[i] == topics[k]
            pairs[i] = k
        else:
            index[main] = k
        for start, text in zip(item['answers']['answer_start'], target[k], strict=True):
            assert a.clean(text) and item['context'][start:start+len(text)] == text
            labels += 1
    assert sorted(pairs.items()) == list(map(tuple, rows(source/'pairs.jsonl')))
    edata = [dict(story=r['context'], questions=[r['question']]) for r in external]
    checks = dict(prompts=dict(train=prompts(first/'input', train, table, True),
                               coqa=prompts(QA/'input', validation, table),
                               external=prompts(source/'input', edata, table)),
                  reader_turns=dict(coqa=tape(DIRECT/'free/questions.tape', validation),
                                    external=tape(source/'questions.tape', edata)),
                  insertion=missing, references=labels, titles=len(names))
    meta = {'topics': topics}
    for panel in SPLITS:
        if panel == 'coqa':
            examples = validation
            refs = [[r['answers']['input_text'][0]] for r in validation]
            readers = a.commitments(examples, 'free')
            streams = ((r[0], [z[0] for z in r[2]['full']]) for r in rows(QA/'raw'))
        else:
            examples, refs = edata, target
            readers = zip(a.reader(source/'full.bin'), a.reader(source/'answer.bin'), strict=True)
            streams = rows(source/'drafts.jsonl')
        samples = []
        for item, (i, seq), commits in zip(examples, streams, readers, strict=True):
            assert i == len(samples) and all(end for _,end in commits)
            samples.append((a.units(item['story']), a.units(item['questions'][0]),
                            a.units(a.decode(seq, table)), [v for v,_ in commits]))
        checks[panel], meta[panel] = replay(panel, samples, refs, weights, extra, pref,
                                           pairs if panel == 'external' else {})
    return checks, meta


def groups(changes):
    total = sum(changes.values())
    remainder = [total-v for v in changes.values()]
    return dict(positive=sum(v > 0 for v in changes.values()), negative=sum(v < 0 for v in changes.values()),
                tied=sum(v == 0 for v in changes.values()), net=total, omit_one=[min(remainder), max(remainder)])


def diagnose(meta):
    """Descriptive comparisons of the fixed choices. No retraining or new route."""
    report = {}
    for panel in SPLITS:
        root = HERE/panel
        choices = rows(root/'decisions.jsonl')
        grades = rows(root/'grades.jsonl')
        report[panel] = {}
        outputs = []
        for (i, signal, actions), (idx, _, available, marks) in zip(choices, grades, strict=True):
            assert i == idx == len(outputs)
            def correct(k):
                route = actions[k][0]
                return marks[3+k if route == 2 else route][1]
            joint = marks[signal[-1]][1]
            # Successively allow the other prepared proposal, either
            # reader, then any shared interval with hindsight.
            fixed = correct(0)
            offer = joint | marks[3][1]
            either = marks[0][1] | marks[1][1]
            outputs.append(dict(intact=fixed, joint=joint, shortcut=correct(6), filter=correct(5),
                                wrong=correct(3), either=either, offer=offer, proposals=either | offer,
                                any=either | available, available=available, changed=not meta[panel][i],
                                use=int(actions[0][0] == 2)))
        panels = {panel: list(range(len(outputs)))}
        if panel == 'external':
            crosses = rows(root/'mixed.jsonl')
            left = [i for i,j,_,_ in crosses]
            right = [j for i,j,_,_ in crosses]
            panels = {'paired': left, 'extended': right, 'originals': sorted(set(panels[panel])-set(right))}
        for name, indices in panels.items():
            subset = [outputs[i] for i in indices]
            affected = [x for x in subset if x['changed']]
            counts = {key: sum(r[key] for r in subset) for key in outputs[0]}
            counts.update(n=len(subset), changed_intact=sum(r['intact'] for r in affected),
                          changed_wrong=sum(r['wrong'] for r in affected),
                          inserted_over_hit=sum(r['joint'] and not r['intact'] for r in subset),
                          ignored_hit=sum(r['offer'] and not r['joint'] and not r['intact'] for r in subset),
                          double_miss_gains=sum(r['intact'] and not r['either'] for r in subset))
            report[panel][name] = counts
    lost, copied, sufficient = Counter(), Counter(), Counter()
    topics = defaultdict(Counter)
    both = Counter()
    for i, j, states, _ in crosses:
        s, t = outputs[i], outputs[j]
        assert states[0][1] == s['intact'] and states[7][1] == t['intact']
        topic = meta['topics'][i]
        assert topic == meta['topics'][j]
        for k in ('joint', 'shortcut', 'filter', 'intact', 'offer', 'either', 'proposals', 'any', 'available'):
            both[k] += s[k] & t[k]
            topics[k][topic] += (s['intact'] & t['intact']) - (s[k] & t[k])
        if states[7][5]:
            copied['total'] += 1
            copied['right'] += states[7][1]
        if s['intact'] and not t['intact']:
            first = next((k for k in ('offer','proposals','any') if t[k]), 'unreachable')
            lost[first] += 1
            if states[7][5]:
                copied['broken_via_interval' if t['use'] else 'broken_via_reader'] += 1
            for bit, name in [(4,'draft'),(2,'passage'),(1,'readers')]:
                sufficient[name+'_wrong'] += 1-states[bit][1]
                sufficient[name+'_same_wrong_text'] += states[bit][0] == states[7][0]
    return dict(panels=report, both=both, losses=lost, copy=copied, single_change=sufficient,
                by_title={k: groups(topics[k]) for k in ('joint', 'filter', 'shortcut')})


def verify(folder):
    info = read(folder/'checks.json')
    assert info['program'] == sha(Path(__file__))
    assert info['reader'] == sha(HERE/'independent.py')
    assert all(sha(folder/k) == h for k,h in info['files'].items())
    assert sha(folder/'sealed.json') == read(HERE/'external/design.json')['upstream']
    assert sha(folder/'setup.json') == read(folder/'sealed.json')['files']['setup.json']
    assert sha(HERE/'replay.json') == info['replay']
    rebuilt = read(HERE/'replay.json')
    assert rebuilt['code'] == info['reader']
    for (i, side, gate, grades, literal), (j, signal, actions), (n, _, _, marks) in zip(
            rebuilt['scores'], rows(HERE/'coqa/decisions.jsonl'), rows(HERE/'coqa/grades.jsonl'), strict=True):
        assert i == j == n and side == signal[-1] and gate == actions[0][0]
        for k, m in enumerate((marks[0], marks[1], marks[3])):
            assert grades[k] == [m[1], m[4]] and literal[k] == m[3]
    assert info['report'] == diagnose(read(folder/'groups.json'))
    print('Local checks recorded:', info['local'])
    print('Recount:', info['report'])


if __name__ == '__main__':
    assert __debug__
    if len(sys.argv) == 1:
        verify(HERE/'audit')
    else:
        src, dest = map(Path, sys.argv[1:])
        checked, data = capture(src)
        dest.mkdir()
        save(dest/'groups.json', data)
        for key in ('setup.json', 'sealed.json'):
            with (dest/key).open('xb') as f:
                f.write((src/key).read_bytes())
        save(dest/'checks.json', dict(program=sha(Path(__file__)), reader=sha(HERE/'independent.py'),
             replay=sha(HERE/'replay.json'), files={k.name: sha(k) for k in dest.iterdir()},
             local=checked, report=diagnose(data)))
        verify(dest)
