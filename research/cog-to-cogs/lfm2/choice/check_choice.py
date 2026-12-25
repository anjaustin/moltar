"""Replay the trained switches and independently enumerate the available policies."""
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import median
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preference as net

ARCHIVE = HERE.parent / 'archive'
FAMILIES = {'global': 1, 'length': 3, 'match': 4, 'joint': 12}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serialized(obj):
    return hashlib.sha256((json.dumps(obj, sort_keys=True, indent=2)+'\n').encode()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def grades():
    assert sha(ARCHIVE/'outcomes.jsonl') == '91a76b1b56e56997d11dc9da9792e85556237b7d2bd3670c522e7d15dbfe2859'
    return [r for tag, *r in lines(ARCHIVE/'outcomes.jsonl') if tag == 'coqa']


def addresses(a, b, u, v):
    m = a + 2*b
    d = 0 if u == v else 1 if u < v else 2
    return {'global': 0, 'length': d, 'match': m, 'joint': 3*m+d}


def census(pairs, n):
    counts = [[0, 0] for _ in range(n)]
    for location, winner in pairs:
        counts[location][winner] += 1
    return counts, [int(r > l) for l, r in counts]


def sweep(pairs, n):
    # Enumerate every rule against the per-case winning side using disjoint
    # bit sets. Equal-reward cases contribute a constant separately.
    which = [0]*n
    winners = 0
    for j, (location, side) in enumerate(pairs):
        which[location] |= 1 << j
        winners |= side << j
    scores = []
    for mask in range(1 << n):
        right = sum(w for j, w in enumerate(which) if mask & (1 << j))
        scores.append(len(pairs) - (winners ^ right).bit_count())
    counts, decision = census(pairs, n)
    best = max(scores)
    assert best == scores[sum(x << j for j, x in enumerate(decision))]
    return dict(rules=len(scores), optima=scores.count(best), best=best, counts=counts, policy=decision)


def cases(positions, rewards, side):
    hits = [r[3+x] for x, r in zip(side, rewards, strict=True)]
    return dict(n=len(positions), exact=sum(hits[j] for j in positions),
                f1=fsum(rewards[j][5+side[j]] for j in positions)/len(positions),
                right=sum(side[j] for j in positions),
                gains=sum(hits[j] and not rewards[j][3] for j in positions),
                losses=sum(not hits[j] and rewards[j][3] for j in positions))


def distribution(values, reference):
    return dict(n=len(values), minimum=min(values), median=median(values), maximum=max(values),
                at_least=sum(v >= reference for v in values),
                frequency={str(k): n for k, n in Counter(values).items()})


def audit(tape, rows, matrix, model, decisions):
    prior = grades()
    assert len(rows) == len(prior) == len(matrix) == 500 and len(tape) == 7199
    lessons = []
    for i, (j, e, f, l, r, ask, a, b, u, v) in enumerate(tape):
        assert i == j and ask == (e and f and l != r) and l <= e and r <= f
        if ask:
            assert a in (0, 1) and b in (0, 1)
            lessons.append((addresses(a, b, u, v), r))
        else:
            assert a is None and b is None
    assert len(lessons) == 746
    signals = []
    groups = defaultdict(list)
    for i, ((j, a, b, u, v, fresh, domain), old) in enumerate(zip(rows, prior, strict=True)):
        assert [i, a, b] == old[:3] and i == j and (v < u) == old[-1]
        assert (a, b) == tuple((x >> i) & 1 for x in matrix[i][:2])
        signals.append(addresses(a, b, u, v))
        for k in ('all', 'fresh' if fresh else 'repeated', domain, 'unique' if a != b else 'ambiguous'):
            groups[k].append(i)
    assert len(groups['fresh']) == 465 and len(groups['unique']) == 66
    rules = dict(left=[0]*len(rows), right=[1]*len(rows),
                 explicit_left=[int(b and not a) for _, a, b, *_ in rows],
                 explicit_right=[int(b or not a) for _, a, b, *_ in rows],
                 shorter=[int(v < u) for _, _, _, u, v, *_ in rows])
    checks = {}
    actions, cross = decisions['actions'], decisions['cross']
    assert len(actions) == len(cross) == len(rows)
    assert len(model['shifted']) == len(lessons)-1
    for mode, n in FAMILIES.items():
        samples = [(k[mode], side) for k, side in lessons]
        train = sweep(samples, n)
        assert train['counts'] == model['counts'][mode] and train['policy'] == model['learned'][mode]
        val = [(loc[mode], int(row[4])) for loc, row in zip(signals, prior, strict=True)
               if row[3] != row[4]]
        constant = sum(r[3] and r[4] for r in prior)
        oracle = sweep(val, n)
        eligible = [z[mode] for z in signals]
        # Check every rotated training reward against the original address
        # sequence. No switch implementation is used for this count.
        rotate = []
        for s, t in enumerate([model['learned'], *model['shifted'], model['reversed']]):
            pairs = [(k, 1-w if s == len(samples) else samples[(j+s) % len(samples)][1])
                     for j, (k, w) in enumerate(samples)]
            _, table = census(pairs, n)
            assert table == t[mode]
            opts = [table[x] for x in eligible]
            assert all(y == ((v[mode] >> s) & 1) for y, v in zip(opts, actions, strict=True))
            rotate.append(sum(r[3+y] for r, y in zip(prior, opts, strict=True)))
            if s == 0:
                rules[mode] = opts
            if s == len(samples):
                rules['reversed_'+mode] = opts
        draft_scores = []
        for s in range(len(rows)):
            correct = 0
            for j, (_, _, _, u, v, *_) in enumerate(rows):
                a, b = [(x >> j) & 1 for x in matrix[(j+s) % len(rows)][:2]]
                selected = train['policy'][addresses(a, b, u, v)[mode]]
                assert selected == ((cross[j][mode] >> s) & 1)
                correct += prior[j][3+selected]
            draft_scores.append(correct)
        assert draft_scores[0] == rotate[0]
        checks[mode] = dict(training=train, validation=oracle, baseline_joint_hits=constant,
                            ceiling=constant+oracle['best'],
                            shifted_rewards=distribution(rotate[1:-1], rotate[0]),
                            shifted_drafts=distribution(draft_scores[1:], rotate[0]))
    report = {sub: {k: cases(indices, prior, choices) for k, choices in rules.items()}
              for sub, indices in groups.items()}
    previous = load(ARCHIVE/'whole-results.json')['summary']
    for name, field in [('left', 'full_reader'), ('right', 'answer_reader'), ('shorter', 'shorter'),
                        ('explicit_left', 'witness'), ('explicit_right', 'reverse_tie')]:
        for k in ('exact', 'f1'):
            assert report['all'][name][k] == previous[field][k]
    pairs = {}
    for mode in FAMILIES:
        assert report['all'][mode]['exact'] <= checks[mode]['ceiling']
        pairs[mode] = {}
        for tag in ('left', 'right', 'shorter', 'explicit_left', 'explicit_right', 'match', 'joint'):
            choices = list(zip(rules[tag], rules[mode], prior, strict=True))
            pairs[mode][tag] = dict(switches=sum(a != b for a, b, _ in choices),
                                    gain=sum(r[3+b] and not r[3+a] for a, b, r in choices),
                                    loss=sum(r[3+a] and not r[3+b] for a, b, r in choices))
    return dict(metrics=report, controls=checks, pairs=pairs,
                either=sum(a[3] or a[4] for a in prior), neither=sum(not any(a[3:5]) for a in prior))


def replay(folder):
    design = load(folder/'design.json')
    for k, h in design['sources'].items():
        path = {'pulse.py': HERE.parents[1]/'generation/pulse.py', 'whole.py': ARCHIVE/'whole.py'}.get(k, HERE/k)
        assert sha(path) == h, path
    assert net.verify() == design['arithmetic']
    seal = load(folder/'committed.json')['files']
    for k in ('train.jsonl', 'design.json', 'validation.jsonl', 'trained.json'):
        assert sha(folder/k) == seal[k], k
    assert all(seal[k] == h for k, h in load(folder/'trained.json')['files'].items())
    assert sha(folder/'matrix.json') == load(ARCHIVE/'evidence.json')['summaries']['whole-01/outputs.json']
    tape = lines(folder/'train.jsonl')
    rows = lines(folder/'validation.jsonl')
    matrix = load(folder/'matrix.json')
    model = net.fit(tape)
    assert serialized(model) == seal['tables.json']
    actions = net.decide([model['learned'], *model['shifted'], model['reversed']], [r[1:5] for r in rows])
    cross = list(net.shifted_drafts(model['learned'], matrix, [r[3:5] for r in rows]))
    decisions = dict(actions=actions, cross=cross)
    assert serialized(decisions) == seal['decisions.json']
    receipt = load(folder/'results.json')
    assert receipt['committed'] == sha(folder/'committed.json')
    actual = audit(tape, rows, matrix, model, decisions)
    assert actual == receipt['report']
    print('Verified all 7,199 feedback events,', len(model['shifted']), 'rotations, 500 validation choices',
          'and 499 draft shifts for each of the four observation sets.')
    print({k: actual['metrics']['all'][k]['exact'] for k in FAMILIES})


if __name__ == '__main__':
    assert __debug__
    replay(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE/'record')
