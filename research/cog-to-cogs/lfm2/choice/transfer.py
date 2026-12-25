"""Separate control: learn the selection rule without the evaluated source.

For each of CoQA's five sources, remove its entire contribution to the
switch's training, freeze that table and use it on that source's 100
validation questions. The underlying two readers are not retrained.
Compare all four observation sets, with the main rule and controls fixed.
The source name assigns folds only. Never present it as an input bit.
"""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_choice as audit
import preference as net


def save(path, obj):
    with path.open('x') as f:
        print(json.dumps(obj, sort_keys=True, indent=2), file=f)


def source_map(out, record):
    import collect as src
    train = src.build.dataset(src.B, 'train', answers=False)
    validation = src.build.dataset(src.B, 'validation', answers=False)
    names = sorted({r['source'] for r in train})
    assert len(names) == 5
    rows = audit.lines(record/'validation.jsonl')
    for x, row in zip(validation, rows, strict=True):
        assert x['source'] == row[-1]
    for name in names:
        seen = {r['story'] for r in train if r['source'] != name}
        other = {r['story'] for r in validation if r['source'] == name}
        assert not (seen & other)
    save(out/'sources.json', dict(names=names, index=''.join(str(names.index(r['source'])) for r in train),
         train=src.build.FILES['train'][1], validation=src.build.FILES['validation'][1]))


def predict(out, record):
    info = audit.load(out/'sources.json')
    conditional = (record/'withheld.jsonl').exists()
    tape = audit.lines(record/('withheld.jsonl' if conditional else 'train.jsonl'))
    tests = audit.lines(record/'validation.jsonl')
    index = [info['names'][int(i)] for i in info['index']]
    assert len(index) == len(tape) == 7199 and len(tests) == 500
    actions = [None]*len(tests)
    details = {}
    for name in info['names']:
        fit = [r.copy() for i, r in enumerate(tape) if index[i] != name]
        unknown = [r for r in fit if r[5] and r[6] is None]
        assert not unknown or (conditional and len(unknown) == 1 and unknown[0][0] == 6734)
        possible = []
        for value in range(4 if unknown else 1):
            if unknown:
                unknown[0][6:8] = [value & 1, value >> 1]
            model = net.fit(fit)
            # Cross-check every trained table against the scalar calculation.
            for key, width in net.BANKS.items():
                observations = [(audit.addresses(*r[6:])[key], r[4]) for r in fit if r[5]]
                counts, flags = audit.census(observations, width)
                assert counts == model['counts'][key] and flags == model['learned'][key]
            possible.append(model['learned'])
        assert all(z == possible[0] for z in possible)
        cases = [r for r in tests if r[-1] == name]
        assert len(cases) == 100
        choices = net.decide([model['learned']], [r[1:5] for r in cases])
        for r, a in zip(cases, choices, strict=True):
            assert actions[r[0]] is None
            actions[r[0]] = a
        details[name] = dict(kept=len(fit), lessons=sum(r[5] for r in fit), learned=model['learned'])
    assert all(actions)
    return dict(details=details, decisions=actions, source=audit.sha(Path(__file__)),
                committed=audit.sha(record/'committed.json'), split=audit.sha(out/'sources.json'))


def score(out, record, choices):
    prior = audit.grades()
    tests = audit.lines(record/'validation.jsonl')
    result = audit.load(record/'results.json')
    baseline = (result['cases'][0] if 'cases' in result else result['report'])['controls']
    metrics = {}
    for k in net.BANKS:
        route = [v[k] for v in choices['decisions']]
        fixed = [baseline[k]['training']['policy'][audit.addresses(*r[1:5])[k]] for r in tests]
        assert Counter(r[-1] for r in tests) == {k: 100 for k in choices['details']}
        metrics[k] = dict(action_changes=sum(a != b for a, b in zip(fixed, route, strict=True)),
            gains=sum(r[3+b] and not r[3+a] for a, b, r in zip(fixed, route, prior, strict=True)),
            losses=sum(r[3+a] and not r[3+b] for a, b, r in zip(fixed, route, prior, strict=True)),
            all=audit.cases(range(len(tests)), prior, route),
            sources={name: audit.cases([r[0] for r in tests if r[-1] == name], prior, route)
                     for name in choices['details']})
    return dict(receipt=audit.sha(out/'choices.json'), details=choices['details'], metrics=metrics)


def run(record, out, capture):
    if capture:
        out.mkdir()
        source_map(out, record)
    choices = predict(out, record)
    if capture:
        save(out/'choices.json', choices)
    assert audit.load(out/'choices.json') == choices
    result = score(out, record, choices)
    if capture:
        save(out/'results.json', result)
    assert audit.load(out/'results.json') == result
    print('Removed evaluated source from preference training:')
    for k, v in result['metrics'].items():
        print(k, v['all']['exact'], v['all']['f1'], 'switches/gains/losses:', v['action_changes'],
              v['gains'], v['losses'])


if __name__ == '__main__':
    assert __debug__
    if len(sys.argv) == 1:
        run(HERE/'bounds', HERE/'transfer', False)
    elif len(sys.argv) == 4 and sys.argv[1] == 'record':
        run(Path(sys.argv[2]), Path(sys.argv[3]), True)
    else:
        sys.exit('transfer.py [record OBSERVATIONS NEW_FOLDER]')
