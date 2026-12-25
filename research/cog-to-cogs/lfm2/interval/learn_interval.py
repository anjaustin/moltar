"""Local training and prediction from verified CoQA observations. No model calls."""
from collections import Counter
from pathlib import Path
from ast import literal_eval
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/'choice'))
import interval_net as net
import observed
import learn_choice as previous
import recount_interval as recount
from check_choice import lines, load, serialized, sha
from learn_choice import B, QA, save, src, write_rows

BOUNDS = observed.BOUNDS
FILES = ('PLAN.md', 'interval_net.py', 'learn_interval.py', 'grade_interval.py', 'recount_interval.py',
         'verify_net.py')


def sources():
    design = load(BOUNDS/'design.json')
    assert previous.lock() == design['sources']
    assert sha(BOUNDS/'observed.json') == 'e48045c173d17e1939c58e2b036585ceb4e08c047911e8ff6655198fb901ef3d'
    assert sha(BOUNDS/'committed.json') == '99ebd9eebde6fb1ddcb8c2527e15f6753dd9a57396fedc88d5998f57caa5501d'
    assert sha(BOUNDS/'validation.jsonl') == load(BOUNDS/'committed.json')['files']['validation.jsonl']
    assert sha(BOUNDS/'matrix.json') == '930710d82636108d62ea9c6d2b750e3fc22eca058c2a1de09844d3df3680d6fe'
    first = load(B/'lfm2-train-01/freeze.json')['lock']
    assert all(sha(src.SRC/k) == h for k, h in first['sources'].items())
    assert sha(QA/'sealed.json') == first['validation']
    previous.verify(QA, 'sealed.json')
    scripts = [HERE/k for k in FILES]
    scripts += [BOUNDS.parent/k for k in ('observed.py', 'check_choice.py', 'learn_choice.py',
                'collect.py', 'preference.py', 'recover.py', 'bounds/observed.json',
                'bounds/committed.json', 'bounds/validation.jsonl', 'bounds/matrix.json',
                'bounds/withheld.jsonl', 'transfer/sources.json', 'spans.py')]
    scripts += [src.SRC/k for k in ('generation/pulse.py', 'integration/dialogue/build.py',
                                  'integration/dialogue/metrics.py', 'integration/dialogue/direct/score_direct.py')]
    return {str(k.relative_to(src.SRC)): sha(k) for k in scripts}


def words(ids, table):
    assert ids[-1] == 7 and [t for t in ids if table[t][0]] == [7]
    return tuple(src.build.tokens(b''.join(table[t][1] for t in ids[:-1]).decode()))


def inputs(row):
    return tuple(src.build.tokens(row['story'])), tuple(src.build.tokens(row['questions'][0]))


def train(out):
    lock = sources()
    prior = load(BOUNDS/'observed.json')
    observed.verify(prior)
    ids = observed.recorded(B/'lfm2-train-01', B/'lfm2-train-02')
    assert len(ids) == 745 and serialized(ids) == prior['observed']['ids']
    data = src.build.dataset(B, 'train')
    domains = Counter(data[i]['source'] for i in ids)
    banks = {'intact': net.Bank(len(ids)), 'reverse': net.Bank(len(ids), True)}
    banks.update({s: net.Bank(len(ids)-domains[s]) for s in sorted(domains)})
    table = src.vocab()
    out.mkdir()
    save(out/'design.json', dict(sources=lock, revision=src.build.REV, dataset=src.build.FILES,
                                 draft_ids=serialized(ids), native=sha(QA/'sealed.json'), domains=domains,
                                 width=net.WIDTH, columns=50))
    traces = []
    for i, seq in ids.items():
        row = data[i]
        pool = net.Pool(*inputs(row), words(seq, table))
        assert len(pool.columns) == 50
        event = {}
        for name, bank in banks.items():
            if name != row['source']:
                bank.step(pool, lambda: tuple(src.build.tokens(row['answers']['input_text'][0])))
                event[name] = bank.trace[-1]
        traces.append([i, row['source'], event])
    write_rows(out/'training.jsonl', traces)
    for name, bank in banks.items():
        weights, independent = bank.freeze()
        # Save both frozen views, using a sorted literal address per line.
        for method, state in [('switch', weights), ('scalar', independent)]:
            entries = sorted((repr(k), v) for k, v in state.items() if v)
            write_rows(out/f'{name}.{method}', entries)
        assert sha(out/f'{name}.switch') == sha(out/f'{name}.scalar')
    assert lock == sources()
    stats = recount.training(traces)
    save(out/'trained.json', dict(files={f.name: sha(f) for f in out.iterdir()}, stats=stats))
    print('Training:', stats['intact'], 'nonzero addresses:', len(lines(out/'intact.switch')))
    print('Frozen:', sha(out/'trained.json'))


def validation():
    rows = src.build.dataset(B, 'validation', answers=False)
    table = src.vocab()
    drafts = []
    for i, entry in enumerate(lines(QA/'raw')):
        assert entry[0] == i and 'answers' not in rows[i]
        drafts.append(words([s[1] for s in entry[2]['full']], table))
    assert len(rows) == len(drafts) == 500
    return rows, drafts


def choose(pool, model, mode=None):
    if not pool.n:
        return None
    if mode == 'longest':
        value = [b-a for a, b, *_ in pool.spans]
        index = net.winner(net.pack(value), pool.n)
        assert index == value.index(max(value))
    else:
        index = pool.choose(*model)
    return list(pool.spans[index][:2])


def weights(path):
    return {literal_eval(k): v for k, v in lines(path)}


def predict(out):
    trained = previous.verify(out, 'trained.json')
    assert sources() == load(out/'design.json')['sources']
    models = {k: (weights(out/f'{k}.switch'), weights(out/f'{k}.scalar')) for k in trained['stats']}
    rows, drafts = validation()
    policy = load(BOUNDS/'observed.json')['choices']
    signals = lines(BOUNDS/'validation.jsonl')
    matrix = load(BOUNDS/'matrix.json')
    baseline = previous.net.decide([policy], [r[1:5] for r in signals])
    shifted = list(previous.net.shifted_drafts(policy, matrix, [r[3:5] for r in signals]))
    choices = []
    for i, (row, (pair, ends)) in enumerate(zip(rows, src.candidates(rows, 'free'), strict=True)):
        assert ends == [1, 1] and list(map(len, pair)) == signals[i][3:5]
        doc, query = inputs(row)
        draft, other = drafts[i], drafts[(i+1) % len(rows)]
        pool = net.Pool(doc, query, draft)
        normal = models['intact']
        controls = {'learned': choose(pool, normal),
                    'blank': choose(pool, ({}, {})),
                    'longest': choose(pool, None, 'longest'),
                    'reverse': choose(pool, models['reverse']),
                    'maximal': choose(net.Pool(doc, query, draft, maximal=True), normal),
                    'draft_only': choose(net.Pool(draft, query, draft), normal),
                    'other': choose(net.Pool(doc, query, other), normal),
                    'withheld': choose(pool, models[row['source']])}
        assert tuple(controls) == recount.ARMS
        flags = []
        for k, seq in enumerate((draft, other)):
            bits = [(mask >> i) & 1 for mask in matrix[(i+k) % len(rows)][:2]]
            assert bits == [int(any(seq[j:j+len(c)] == tuple(c) for j in range(len(seq)))) for c in pair]
            flags.append(bits)
        assert signals[i][1:3] == flags[0]
        prior = [baseline[i]['joint'], (shifted[i]['joint'] >> 1) & 1]
        actions = []
        for arm, pointer in controls.items():
            s = int(arm == 'other')
            route = net.number(net.route().run((*flags[s], int(pointer is not None), prior[s])))
            actions.append([route, pointer])
        choices.append([i, prior, pool.n, actions])
    write_rows(out/'actions.jsonl', choices)
    previous.verify(out, 'trained.json')
    assert sources() == load(out/'design.json')['sources']
    save(out/'committed.json', dict(files={k: sha(out/k) for k in ('trained.json', 'actions.jsonl')}))
    print('Frozen', len(choices), 'validation actions in each of', len(recount.ARMS), 'arms:',
          sha(out/'committed.json'))


if __name__ == '__main__':
    assert __debug__
    {'train': train, 'predict': predict}[sys.argv[1]](Path(sys.argv[2]))
