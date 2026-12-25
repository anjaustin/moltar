"""Offline recount. Reconstruct routing from observations and re-use recorded grades."""
from collections import defaultdict, Counter
from math import fsum
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'choice'))
from check_choice import addresses, grades, lines, load, sha

BOUNDS = HERE.parent/'choice/bounds'
ARMS = ('learned', 'blank', 'longest', 'reverse', 'maximal', 'draft_only', 'other', 'withheld')


def training(traces):
    assert len(traces) == 745
    assert [t[0] for t in traces] == [r[0] for r in lines(BOUNDS/'withheld.jsonl') if r[6] is not None]
    info = load(BOUNDS.parent/'transfer/sources.json')
    counts = defaultdict(Counter)
    for i, domain, data in traces:
        assert info['names'][int(info['index'][i])] == domain
        assert set(data) == {'intact', 'reverse', *info['names']}-{domain}
        for name, (n, win, first, good, writes) in data.items():
            assert data['intact'][0:3:2] == [n, first]
            assert 0 <= win < n and (first is None or 0 <= first < n)
            assert good in (0, 1) and 0 <= writes <= 100 and not (writes % 2)
            assert not good or first is not None
            assert not writes or (not good and first is not None)
            assert first != win or good
            c = counts[name]
            c['questions'] += 1
            c['intervals'] += n
            c['available'] += first is not None
            c['correct_before_teaching'] += good
            c['updates'] += bool(writes)
            c['writes'] += writes
    assert counts['intact']['available'] == 496
    return dict(counts)


def evaluate(choices, outcomes):
    signals = lines(BOUNDS/'validation.jsonl')
    matrix = load(BOUNDS/'matrix.json')
    policy = load(BOUNDS/'observed.json')['choices']['joint']
    groups = defaultdict(list)
    scores = defaultdict(list)
    previous = grades()
    assert len(choices) == len(outcomes) == len(previous) == len(signals) == len(matrix) == 500
    for i, (case, observed, prior, signal) in enumerate(zip(choices, outcomes, previous, signals, strict=True)):
        index, sides, count, actions = case
        j, available, maximal, marks = observed
        assert index == j == i == prior[0] == signal[0]
        assert count > 0 and maximal <= available and len(actions) == len(marks) == len(ARMS)
        assert len(sides) == 2
        flags = []
        for s, side in enumerate(sides):
            bits = [(m >> i) & 1 for m in matrix[(i+s) % len(matrix)][:2]]
            flags.append(bits)
            assert side == policy[addresses(*bits, *signal[3:5])['joint']]
        assert flags[0] == signal[1:3] == prior[1:3]
        left, right = [(prior[3+k], prior[5+k]) for k in (0, 1)]
        pair = [left, right]
        scores['span_reader'].append(left)
        scores['answer_reader'].append(right)
        scores['joint'].append(pair[sides[0]])
        scores['other_joint'].append(pair[sides[1]])
        for tag, (route, pointer), (exact, f1) in zip(ARMS, actions, marks, strict=True):
            s = int(tag == 'other')
            assert 0 <= f1 <= 1 and exact in (0, 1) and (not exact or f1 == 1)
            assert route == (2 if not any(flags[s]) and pointer is not None else sides[s])
            if pointer is None:
                assert tag == 'other' and not exact and not f1
            else:
                assert 0 <= pointer[0] < pointer[1]
            if tag not in ('draft_only', 'other'):
                assert exact <= available
            if tag == 'maximal':
                assert exact <= maximal
            scores[tag+'_alone'].append((exact, f1))
            scores[tag].append((exact, f1) if route == 2 else pair[route])
        for group in ('all', signal[6], 'fresh' if signal[5] else 'repeated',
                      'offered' if left[0] or right[0] else 'missed_by_both',
                      'reader_in_draft' if any(flags[0]) else 'no_reader_in_draft',
                      'available' if available else 'unavailable'):
            groups[group].append(i)
        if available and not maximal:
            groups['needs_boundary'].append(i)
        if available and not left[0] and not right[0]:
            groups['new_opportunity'].append(i)
    assert [len(groups[k]) for k in ('fresh', 'offered', 'available', 'needs_boundary',
                                     'new_opportunity')] == [465, 142, 316, 89, 212]
    baseline = scores['joint']

    def compare(x, y, positions):
        return dict(gain=sum(bool(x[j][0] and not y[j][0]) for j in positions),
                    loss=sum(bool(y[j][0] and not x[j][0]) for j in positions))

    def report(x, indices):
        return dict(exact=sum(x[i][0] for i in indices),
                    f1=fsum(x[i][1] for i in indices)/len(indices), **compare(x, baseline, indices))

    result = {tag: dict(n=len(idx), scores={k: report(x, idx) for k, x in scores.items()})
              for tag, idx in groups.items()}
    assert result['all']['scores']['joint']['exact'] == 133
    assert scores['learned'] == [a if any(r[1:3]) else b for a, b, r in
                                 zip(baseline, scores['learned_alone'], signals, strict=True)]
    return dict(groups=result, paired={k: compare(scores['learned'], x, groups['all'])
                                       for k, x in scores.items()},
                interval_actions={tag: sum(a[3][k][0] == 2 for a in choices)
                                  for k, tag in enumerate(ARMS)})


def verify(record):
    summary = load(record/'results.json')
    assert all(sha(record/k) == h for k, h in summary['files'].items())
    design, trained = load(record/'design.json'), load(record/'trained.json')
    assert all(sha(HERE.parents[1]/k) == h for k, h in design['sources'].items())
    for k in ('design.json', 'training.jsonl'):
        assert sha(record/k) == trained['files'][k]
    assert all(sha(record/k) == h for k, h in load(record/'committed.json')['files'].items())
    assert training(lines(record/'training.jsonl')) == trained['stats']
    for k in trained['stats']:
        assert trained['files'][k+'.switch'] == trained['files'][k+'.scalar']
    report = evaluate(lines(record/'actions.jsonl'), lines(record/'grades.jsonl'))
    assert report == summary['report']
    print('Training and validation receipts verified. Gains and losses vs the prior joint preference:')
    for name, r in report['groups']['all']['scores'].items():
        print(name, r['exact'], r['f1'], r['gain'], r['loss'])
    for tag in ('fresh', 'missed_by_both', 'new_opportunity', 'no_reader_in_draft', 'needs_boundary'):
        group = report['groups'][tag]
        print(tag, group['n'], group['scores']['learned'])


if __name__ == '__main__':
    assert __debug__
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE/'record')
