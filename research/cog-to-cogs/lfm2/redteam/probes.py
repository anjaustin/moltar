"""Freeze restricted banks and transfer the original route without new labels."""
from copy import copy
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import independent as audit
import challenge as capture
from challenge import BASE, RECORD, old, sha, load, lines, save, src, write_rows
from learn_interval import net

FEATURES = {
    'anonymous': (6, 7, 8, 9, 10, *range(12, 27), 48, 49),
    'no_question': (*range(17), 19, 22, 46, 47, 48)
}
ARMS = ('intact', 'anonymous', 'no_question', 'next_question', 'draft_only', 'filter', 'shortcut')


def provenance():
    return {key: sha(HERE/key) for key in ('PLAN.md', 'challenge.py', 'probes.py', 'independent.py')}


def project(pool, selection):
    view = copy(pool)
    view.fields = [tuple(row[j] for j in selection) for row in pool.fields]
    view.columns = list(zip(*view.fields, strict=True))
    return view


def restricted(out):
    before = capture.integrity()
    data, table = audit.coqa('train'), audit.native()
    drafts = audit.observations()
    assert old.serialized(drafts) == load(RECORD/'design.json')['draft_ids']
    out.mkdir()
    planned = provenance()
    banks = {k: net.Bank(len(drafts)) for k in FEATURES}
    for i, seq in sorted(drafts.items()):
        row = data[i]
        pool = net.Pool(*old.inputs(row), audit.units(audit.decode(seq, table)))
        for name, subset in FEATURES.items():
            banks[name].step(project(pool, subset), lambda: audit.units(row['answers']['input_text'][0]))
    counts = {}
    for k, bank in banks.items():
        active, scalar = bank.freeze()
        frozen = sorted((repr(key), v) for key, v in active.items() if v)
        assert frozen == sorted((repr(key), v) for key, v in scalar.items() if v)
        write_rows(out/(k+'.weights'), frozen)
        write_rows(out/(k+'.trace'), bank.trace)
        counts[k] = dict(nonzero=len(frozen), updates=sum(v[-1] != 0 for v in bank.trace),
                         before=sum(v[3] for v in bank.trace), fields=FEATURES[k])
    assert planned == provenance() and before == capture.integrity()
    save(out/'frozen.json', dict(parent=before, code=planned, stats=counts,
                                files={p.name: sha(p) for p in out.iterdir()}))
    print('Restricted votes:', counts, 'seal', sha(out/'frozen.json'))


def load_models(out):
    receipt = old.previous.verify(out, 'frozen.json')
    assert receipt['parent'] == capture.integrity() and receipt['code'] == provenance()
    normal = tuple(old.weights(BASE/('intact.'+k)) for k in ('switch', 'scalar'))
    models = {'intact': normal}
    for k in FEATURES:
        values = old.weights(out/(k+'.weights'))
        models[k] = (values, values)
    return models


def inputs(src_dir):
    """All scoring inputs except references. Preserve every original row index."""
    if src_dir is None:
        rows = audit.coqa('validation', answers=False)
        records = lines(src.QA/'raw')
        ids = [[z[1] for z in r[2]['full']] for r in records]
        pairs = list(audit.commitments(rows, 'free'))
        mapping = {}
    else:
        seal = old.previous.verify(src_dir, 'sealed.json')
        assert load(src_dir/'setup.json')['locks'] == capture.integrity()
        supplied, mapping = capture.data()
        rows = [dict(story=r['context'], questions=[r['question']]) for r in supplied]
        assert sorted(mapping.items()) == list(map(tuple, lines(src_dir/'pairs.jsonl')))
        results = lines(src_dir/'drafts.jsonl')
        assert [r[0] for r in results] == list(range(len(rows)))
        ids = [v for _, v in results]
        assert sum(bool(s) for s in ids) == seal['counts']['ended']
        pairs = list(zip(audit.reader(src_dir/'full.bin'), audit.reader(src_dir/'answer.bin'), strict=True))
    table = src.vocab()
    items = []
    for row, seq, replies in zip(rows, ids, pairs, strict=True):
        text = None
        if seq:
            try:
                text = audit.decode(seq, table)
            except UnicodeDecodeError:
                pass
        pair = [tuple(words) if end else None for words, end in replies]
        doc, question = old.inputs(row)
        items.append((doc, question, audit.units(text) if text is not None else None, pair, text, seq))
    return items, mapping


def preference(pair, seq, table, matcher, policy):
    if not seq or None in pair:
        return None
    found, _, invalid = old.previous.signal([list(p) for p in pair], seq, table, matcher)
    if invalid:
        return None
    u, v = map(len, pair)
    verdict = old.previous.net.decide([policy], [[*found, u, v]])[0]['joint']
    return [*found, u, v, verdict]


def gate(choice, addr):
    if choice is None:
        return -1
    a, b, _, _, side = choice
    return net.number(net.route().run((a, b, int(addr is not None), side)))


def shortcut(pool, question):
    if not pool.n:
        return None
    scores = []
    for a, b, *_ in pool.spans:
        good = all(x.isalnum() and x not in question for x in pool.draft[a:b])
        scores.append((b-a)*good)
    winner = net.winner(net.pack(scores), pool.n)
    assert winner == scores.index(max(scores))
    return list(pool.spans[winner][:2])


def filter_only(shared, draft):
    """Keep the candidate set fixed and replace just the extension signals."""
    view = copy(shared)
    positions = {(a, b): i for i, (a, b, *_) in enumerate(draft.spans)}
    view.fields = [draft.fields[positions[a, b]] for a, b, *_ in shared.spans]
    view.columns = list(zip(*view.fields, strict=True))
    return view


def alternatives(item, next_q, weights):
    doc, question, draft, _, _, _ = item
    if not draft:
        return [None]*len(ARMS)
    pool = net.Pool(doc, question, draft)
    fitted = weights['intact']
    controls = {'intact': old.choose(pool, fitted)}
    for name, columns in FEATURES.items():
        controls[name] = old.choose(project(pool, columns), weights[name])
    controls['next_question'] = old.choose(net.Pool(doc, next_q, draft), fitted)
    whole = net.Pool(draft, question, draft)
    controls['draft_only'] = old.choose(whole, fitted)
    controls['filter'] = old.choose(filter_only(pool, whole), fitted)
    controls['shortcut'] = shortcut(pool, question)
    assert tuple(controls) == ARMS
    return list(controls.values())


def decisions(folder, dest, src_dir=None):
    weights = load_models(folder)
    data, pairs = inputs(src_dir)
    table = src.vocab()
    matcher = old.previous.circuits(73)[0]
    policy = load(old.BOUNDS/'observed.json')['choices']
    dest.mkdir()
    lock = dict(trained=sha(folder/'frozen.json'), code=provenance(), arms=ARMS,
                upstream=sha(src_dir/'sealed.json') if src_dir else sha(src.QA/'sealed.json'),
                n=len(data), pairs=len(pairs))
    save(dest/'design.json', lock)
    choices = []
    for i, item in enumerate(data):
        verdict = preference(item[3], item[5], table, matcher, policy)
        addresses = alternatives(item, data[(i+1) % len(data)][1], weights)
        choices.append([i, verdict, [[gate(verdict, addr), addr] for addr in addresses]])
    write_rows(dest/'decisions.jsonl', choices)
    # Bits 2/1/0 select the draft, interval passage and reader pair.
    # Reuse the same two readers on each row. No extra generation.
    cross = []
    for i, j in sorted(pairs.items()):
        offered = []
        for gen in (i, j):
            _, q, draft, _, _, seq = data[gen]
            claims = [preference(data[r][3], seq, table, matcher, policy) for r in (i, j)]
            for mem in (i, j):
                addr = old.choose(net.Pool(data[mem][0], q, draft), weights['intact']) if draft else None
                for vote in claims:
                    offered.append([vote, gate(vote, addr), addr])
        for k, index in [(0, i), (7, j)]:
            assert offered[k] == [choices[index][1], *choices[index][2][0]]
        cross.append([i, j, offered])
    write_rows(dest/'cross.jsonl', cross)
    if not src_dir:
        for fresh, prev in zip(choices, lines(RECORD/'actions.jsonl'), strict=True):
            assert fresh[1][-1] == prev[1][0]
            assert fresh[2][0] == prev[3][0] and fresh[2][4] == prev[3][5]
    assert lock['code'] == provenance() and lock['trained'] == sha(folder/'frozen.json')
    assert lock['upstream'] == sha(src_dir/'sealed.json' if src_dir else src.QA/'sealed.json')
    save(dest/'committed.json', dict(files={p.name: sha(p) for p in dest.iterdir()}))
    print('Sealed', len(choices), 'rows and', len(cross), 'crosses:', sha(dest/'committed.json'))


if __name__ == '__main__':
    assert __debug__
    {'train': restricted, 'predict': decisions}[sys.argv[1]](*map(Path, sys.argv[2:]))
