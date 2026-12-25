"""Standard-library recount of branch choices, grades and crossed states."""
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from independent import read, rows, sha, RECORD, CHOICE

ARMS = ('intact', 'anonymous', 'no_question', 'next_question', 'draft_only', 'filter', 'shortcut')
MISS = [-1, 0, 0, 0, 0.0, 0]
POLICY = read(CHOICE/'observed.json')['choices']['joint']


def path(signal, pointer):
    if signal is None:
        return -1
    l, r, a, b, side = signal
    assert l in (0, 1) and r in (0, 1) and 0 < a < 128 and 0 < b < 128
    assert side == POLICY[3*(l+2*r)+(a < b)+2*(a > b)]
    if pointer is not None:
        assert 0 <= pointer[0] < pointer[1]
    return side if l or r or pointer is None else 2


def clean(row):
    raw, tokens, question, pair, common, total = row
    assert pair <= tokens and pair <= question and raw <= tokens and 0 <= common <= total
    return not (tokens or question) and 5*common < 4*total


def hits(positions, x, y):
    return dict(gained=sum(x[i][1] and not y[i][1] for i in positions),
                lost=sum(y[i][1] and not x[i][1] for i in positions))


def stats(indices, outputs):
    group = {}
    for name, outcomes in outputs.items():
        marks = [outcomes[i] for i in indices]
        group[name] = dict(exact=sum(r[1] for r in marks), first=sum(r[2] for r in marks),
                           literal=sum(r[3] for r in marks), f1=fsum(r[4] for r in marks)/len(marks),
                           suffix_only=sum(r[5] for r in marks), missing=sum(r[0] < 0 for r in marks),
                           empty=sum(r[0] == 0 for r in marks),
                           **hits(indices, outcomes, outputs['joint']))
    return dict(n=len(indices), scores=group,
                vs_intact={k: hits(indices, outputs['intact'], v) for k, v in outputs.items()})


def both(pairs, outputs):
    report = {}
    installed = [outputs['intact'][i][1] & outputs['intact'][j][1] for i, j in pairs]
    for name, array in outputs.items():
        together = [array[i][1] & array[j][1] for i, j in pairs]
        report[name] = dict(both=sum(together),
            broken=sum(array[i][1] and not array[j][1] for i, j in pairs),
            repaired=sum(array[j][1] and not array[i][1] for i, j in pairs),
            changed=sum(array[i][0] != array[j][0] for i, j in pairs),
            first_both=sum(array[i][2] & array[j][2] for i, j in pairs),
            literal_both=sum(array[i][3] & array[j][3] for i, j in pairs),
            intact_gains=sum(a and not b for a, b in zip(installed, together, strict=True)),
            intact_losses=sum(b and not a for a, b in zip(installed, together, strict=True)))
    return report


def verify_marks(items):
    labels = {}
    for v in items:
        key, exact, first, literal, f1, suffix = v
        assert all(x in (0, 1) for x in (exact, first, literal, suffix))
        assert 0 <= f1 <= 1 and first <= exact and (not exact or f1 == 1)
        assert key >= 0 or v == MISS
        assert labels.setdefault(key, (exact, first, f1)) == (exact, first, f1)


def factorial(inputs, marks, decisions, results):
    cells = defaultdict(list)
    transitions = Counter()
    causes = Counter()
    for (i, j, offers), (a, b, grades, raw_change) in zip(inputs, marks, strict=True):
        assert i == a and j == b and len(offers) == len(grades) == 8
        verify_marks(grades)
        for k, (info, which, ptr) in enumerate(offers):
            assert which == path(info, ptr)
            assert ptr == offers[k ^ 1][2] and info == offers[k ^ 2][0]
            if which in (0, 1):
                assert grades[k] == results[['left','right'][which]][j if k & 1 else i]
            if which == -1:
                assert grades[k] == MISS
            cells[format(k, '03b')].append(grades[k])
        for k, n in [(0, i), (7, j)]:
            assert grades[k] == results['intact'][n]
            assert offers[k] == [decisions[n][1], *decisions[n][2][0]]
        assert raw_change or grades[0] == grades[4]
        transitions['draft_changed'] += raw_change
        transitions['switch_changed'] += (offers[0][1] == 2) != (offers[7][1] == 2)
        if grades[0][1] and not grades[-1][1]:
            transitions['broken'] += 1
            transitions['new_suffix_only'] += grades[-1][5]
            transitions['lost_shared_availability'] += (results['available'][i][1] and
                                                         not results['available'][j][1])
            transitions['still_shared'] += results['available'][j][1]
            transitions['both_via_interval'] += offers[0][1] == offers[-1][1] == 2
            transitions['both_via_readers'] += offers[0][1] in (0, 1) and offers[-1][1] in (0, 1)
            changed = ''.join(str(int(not grades[k][1])) for k in (4, 2, 1))
            causes[changed] += 1
    indices = range(len(inputs))
    arms = {key: dict(exact=sum(x[1] for x in arr),
                      suffix_only=sum(x[5] for x in arr),
                      changed=sum(x[0] != y[0] for x, y in zip(arr, cells['000'], strict=True)),
                      **hits(indices, arr, cells['000'])) for key, arr in cells.items()}
    return dict(cells=arms, transitions=transitions, single_changes_among_losses=causes)


def summary(choices, outcomes, crosses, mixed, overlaps):
    results = defaultdict(list)
    n = len(choices)
    assert n == len(outcomes) == len(overlaps)
    assert (n, len(crosses)) in ((500, 0), (1787, 787))
    counts = Counter()
    for j, ((i, info, actions), (idx, nrefs, avail, marks)) in enumerate(zip(choices, outcomes, strict=True)):
        assert j == i == idx and nrefs >= 1 and len(marks) == 3+len(ARMS)
        verify_marks(marks)
        counts['invalid_inputs'] += info is None
        counts['use_interval'] += actions[0][0] == 2
        counts['no_shared_intervals'] += actions[0][1] is None
        left, right, draft = marks[:3]
        for label, value in zip(('left', 'right', 'draft'), (left, right, draft)):
            results[label].append(value)
        results['joint'].append(marks[info[-1]] if info else MISS)
        for name, (route, ptr), grade in zip(ARMS, actions, marks[3:], strict=True):
            assert path(info, ptr) == route
            assert ptr is not None or grade == MISS
            if name != 'draft_only':
                assert grade[1] <= avail
            results[name+'_alone'].append(grade)
            results[name].append(MISS if route == -1 else grade if route == 2 else marks[route])
        # Hindsight controls have no output text or F1.
        results['either'].append([None, max(left[1], right[1]), max(left[2], right[2]),
                                  max(left[3], right[3]), None, None])
        results['available'].append([None, avail, 0, 0, None, None])
    panels = {}
    pairs = [(i, j) for i, j, _ in crosses]
    kept = {i for i, row in enumerate(overlaps) if clean(row)}
    real = {k: v for k, v in results.items() if k not in ('either', 'available')}
    if not pairs:
        panels['coqa'] = list(range(n))
        panels['coqa_filtered'] = sorted(kept)
        panels['used_interval'] = [i for i, _, actions in choices if actions[0][0] == 2]
    else:
        assert len(set(x for pair in pairs for x in pair)) == 2*len(pairs)
        extra = {j for i, j in pairs}
        panels['originals'] = [k for k in range(n) if k not in extra]
        panels['paired'] = [i for i, j in pairs]
        panels['extended'] = [j for i, j in pairs]
    sections = {}
    for tag, indices in panels.items():
        block = stats(indices, real)
        for k in ('either','available'):
            block[k] = sum(results[k][j][1] for j in indices)
        block['overlap'] = [sum(overlaps[j][i] for j in indices) for i in range(4)]
        block['near'] = sum(5*overlaps[j][4] >= 4*overlaps[j][5] for j in indices)
        sections[tag] = block
    detail = dict(counts=counts, sections=sections)
    if pairs:
        for tag, selected in [('pairs', pairs), ('filtered', [(i,j) for i,j in pairs if i in kept and j in kept])]:
            info = both(selected, real)
            for name in ('either', 'available'):
                info[name] = dict(both=sum(results[name][i][1] & results[name][j][1] for i, j in selected))
            detail[tag] = dict(n=len(selected), scores=info)
        detail['factorial'] = factorial(crosses, mixed, choices, results)
    else:
        assert not mixed and sha(RECORD/'results.json') == '360ada51cf00956011bf7f8dd6c49919a14b6337a529dd321bbc19f7109d5b29'
        old = read(RECORD/'results.json')['report']['groups']['all']['scores']
        for k, name in [('intact', 'learned'), ('intact_alone','learned_alone'), ('joint','joint'),
                        ('draft_only','draft_only'), ('draft_only_alone','draft_only_alone')]:
            for field in ('exact','f1'):
                assert sections['coqa']['scores'][k][field] == old[name][field]
    return detail


def verify(folder):
    receipt = read(folder/'report.json')
    for name, h in receipt['files'].items():
        assert sha(folder/name) == h, name
    assert all(sha(HERE/k) == h for k, h in receipt['code'].items())
    assert all(sha(folder/k) == h for k, h in read(folder/'committed.json')['files'].items())
    design = read(folder/'design.json')
    assert design['arms'] == list(ARMS) and design['trained'] == sha(folder/'frozen.json')
    for k, h in design['code'].items():
        assert sha(HERE/k) == h
    assert sha(CHOICE/'observed.json') == 'e48045c173d17e1939c58e2b036585ceb4e08c047911e8ff6655198fb901ef3d'
    info = summary(*(rows(folder/(key+'.jsonl')) for key in
                     ('decisions','grades','cross','mixed','overlaps')))
    assert info == receipt['report']
    for tag, part in info['sections'].items():
        print(tag, part['n'], {k: v['exact'] for k,v in part['scores'].items() if not k.endswith('_alone')
                                 or k == 'intact_alone'}, 'either', part['either'])
    if 'pairs' in info:
        print('Both correct:', {k: z['both'] for k,z in info['pairs']['scores'].items()})
        print('Crossed states:', info['factorial'])


if __name__ == '__main__':
    assert __debug__
    for folder in [Path(x) for x in sys.argv[1:]] or [HERE/'coqa', HERE/'external']:
        verify(folder)
