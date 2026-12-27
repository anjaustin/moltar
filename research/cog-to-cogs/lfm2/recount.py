"""Standard library only. Recount the recorded decisions; never launch a model or ADB."""
from collections import defaultdict
from math import fsum
from pathlib import Path
from statistics import median
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export import SEAL, SUMMARIES, read, sha

ARCHIVE = HERE / 'archive'
PUBLIC = {
    'whole-paired.json': '41f495a7a985ff246c0976bbb454c166e85cabf6f747bf0ac4ec0e740a8d1f1e',
    'whole-results.json': '0be6c24d5289752580a5b70b6b56c7681f19502f375d6ded904ef7dcfe0f1c65',
    'outcomes.jsonl': '91a76b1b56e56997d11dc9da9792e85556237b7d2bd3670c522e7d15dbfe2859',
}


def check_files():
    assert sha(ARCHIVE / 'evidence.json') == SEAL
    seal = read(ARCHIVE / 'evidence.json')
    for base, mapping in ((HERE.parent, seal['standalone']), (ARCHIVE, seal['sources']),
                          (ARCHIVE, PUBLIC), (ARCHIVE, {k: seal['summaries'][k] for k in SUMMARIES})):
        for path, digest in mapping.items():
            assert sha(base / path) == digest, path
    for name in seal['sources']:
        if name.endswith('.py'):
            compile((ARCHIVE / name).read_bytes(), name, 'exec')
    print('Matched', len(seal['sources']), 'programs,', len(SUMMARIES), 'original summaries,',
          len(seal['standalone']), 'prior files and', len(PUBLIC), 'compact exports.')


def live(rows, folder):
    result = read(ARCHIVE / folder / 'results.json')
    detail = read(ARCHIVE / folder / 'delay.json')
    counts = result['stats']['all']
    groups = defaultdict(list)
    paired, total = [], []
    for panel, group, _, before, after, plain, switched, opening, retrieval in rows:
        groups[panel, group].append((before, after))
        paired.append(switched + opening - plain)
        total.append(retrieval + opening + switched)
    assert len(rows) == counts['questions'] and len(groups) == counts['groups']
    for i, (word, key) in enumerate([('base', 'before'), ('switch', 'after')]):
        assert sum(r[3+i] for r in rows) == counts[word]
        assert sum(all(v[i] for v in g) for g in groups.values()) == counts['complete_' + key]
    assert sum(r[4] and not r[3] for r in rows) == counts['gain']
    assert sum(r[3] and not r[4] for r in rows) == counts['lose']
    assert median(paired) == detail['median_ns']['all']['difference_with_opening']
    assert median(total) == detail['median_ns']['all']['retrieval_opening_switch']
    print(folder, len(rows), 'questions:', counts['base'], '->', counts['switch'],
          'complete groups:', counts['complete_before'], '->', counts['complete_after'],
          'median paired change (ns):', median(paired))


def initial(rows):
    joint = read(ARCHIVE / 'joint.json')['stats']['all']
    event = read(ARCHIVE / 'merge-01/results.json')['summary']['all']['event']
    assert len({(r[0], r[1]) for r in rows}) == len(rows) == event['n']
    for i, mode in enumerate(('full', 'focused', 'opening', 'follow', 'together', 'event'), 2):
        target = event if mode == 'event' else joint[mode]
        assert sum(r[i] for r in rows) == target['correct']
        assert sum(r[i] and not r[2] for r in rows) == target['gain_vs_full']
        assert sum(r[2] and not r[i] for r in rows) == target['loss_vs_full']
    assert sum(r[5] or r[6] for r in rows) == event['either_correct']
    print('Initial', len(rows), 'questions:', joint['full']['correct'], '->', event['correct'])


def whole(rows):
    results = read(ARCHIVE / 'whole-results.json')
    counts = read(ARCHIVE / 'whole-paired.json')['counts']
    assert [r[0] for r in rows] == list(range(500))
    options = defaultdict(list)
    for _, a, b, left, right, x, y, shorter in rows:
        for key, pick in [('full_reader', 0), ('answer_reader', 1), ('witness', b and not a),
                          ('reverse_tie', b or not a), ('shorter', shorter)]:
            options[key].append(((left, x), (right, y))[pick])
    for key, outcomes in options.items():
        info = results['summary'][key]
        assert sum(ok for ok, _ in outcomes) == info['exact']
        assert fsum(f for _, f in outcomes)/len(rows) == info['f1']
        assert sum(ok and not r[3] for (ok, _), r in zip(outcomes, rows)) == info['gain_vs_reader']
        assert sum(r[3] and not ok for (ok, _), r in zip(outcomes, rows)) == info['loss_vs_reader']
    assert sum(r[3] or r[4] for r in rows) == counts['all']['either']
    unique = [r for r in rows if r[1] != r[2]]
    assert len(unique) == counts['unique']['n']
    assert sum(r[3] or r[4] for r in unique) == counts['unique']['either']
    assert sum(r[3+r[2]] for r in unique) == counts['unique']['witness']
    assert max(z[1] for z in results['shifts'][1:]) == results['controls']['exact']['maximum']
    print('CoQA first questions:', {k: sum(v for v, _ in a) for k, a in options.items()})


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run with assertions enabled.')
    if sys.version_info < (3, 11):
        sys.exit('Use Python 3.11+ to compile the sealed archive.')
    check_files()
    outcomes = defaultdict(list)
    for tag, *row in map(json.loads, (ARCHIVE / 'outcomes.jsonl').read_bytes().splitlines()):
        outcomes[tag].append(row)
    assert set(outcomes) == {'initial', 'phone', 'host', 'coqa'}
    initial(outcomes['initial'])
    live(outcomes['phone'], 'arm-build-01')
    live(outcomes['host'], 'mac-build-01')
    whole(outcomes['coqa'])
