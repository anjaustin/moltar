"""Portable replay of the four possible match observations at the context failure."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_choice as audit
import influence
import preference as net


def verify(out):
    seal = audit.load(out/'committed.json')['files']
    for k in ('withheld.jsonl', 'validation.jsonl', 'trained.json', 'design.json'):
        assert audit.sha(out/k) == seal[k]
    assert all(seal[k] == h for k, h in audit.load(out/'trained.json')['files'].items())
    lock = audit.load(out/'design.json')
    for name, digest in lock['sources'].items():
        path = {'pulse.py': HERE.parents[1]/'generation/pulse.py',
                'whole.py': audit.ARCHIVE/'whole.py'}.get(name, HERE/name)
        assert audit.sha(path) == digest, path
    assert lock['proof'] == audit.sha(HERE/'certificate.py')
    assert lock['evidence'] == audit.sha(HERE/'influence.py')
    assert audit.sha(out/'matrix.json') == audit.load(audit.ARCHIVE/'evidence.json')['summaries']['whole-01/outputs.json']
    assert audit.sha(out/'committed.json') == audit.load(out/'results.json')['committed']
    net.verify()
    tape = audit.lines(out/'withheld.jsonl')
    assert [r[0] for r in tape if r[5] and r[6] is None] == [6734]
    assert tape[6734][7] is None and sum(r[6] is not None for r in tape) == 745
    models, inputs = [], []
    for i in range(4):
        alternate = [r.copy() for r in tape]
        alternate[6734][6:8] = [i & 1, i >> 1]
        inputs.append(alternate)
        models.append(net.fit(alternate))
    assert audit.serialized(models) == seal['possible.json']
    assert all(m['learned'] == models[0]['learned'] for m in models)
    rows, matrix = audit.lines(out/'validation.jsonl'), audit.load(out/'matrix.json')
    cross = list(net.shifted_drafts(models[0]['learned'], matrix, [r[3:5] for r in rows]))
    choices = []
    for m in models:
        policies = [m['learned'], *m['shifted'], m['reversed']]
        actions = net.decide(policies, [r[1:5] for r in rows])
        choices.append(dict(actions=actions, cross=cross))
    assert audit.serialized(choices) == seal['choices.json']
    results = [audit.audit(t, rows, matrix, m, d) for t, m, d in zip(inputs, models, choices, strict=True)]
    assert results == audit.load(out/'results.json')['cases']
    assert [influence.changes(t) for t in inputs] == audit.load(out/'influence.json')
    span = audit.load(out/'spans.json')
    assert span['parent'] == audit.sha(out/'results.json') and span['code'] == audit.sha(HERE/'spans.py')
    for k in net.BANKS:
        assert all(r['metrics']['all'][k] == results[0]['metrics']['all'][k] for r in results)
        v = results[0]['metrics']['all'][k]
        print(k, models[0]['learned'][k], 'exact', v['exact'], 'F1', v['f1'])
    print('Verified 4 possible training observations, all tables, 500 choices and both shift controls.')


def export(run, matrix, dest):
    dest.mkdir()
    for name in ('withheld.jsonl', 'validation.jsonl', 'trained.json', 'design.json', 'committed.json',
                 'results.json', 'spans.json', 'matrix.json'):
        source = matrix if name == 'matrix.json' else run/name
        with (dest/name).open('xb') as f:
            f.write(source.read_bytes())
    tape = audit.lines(dest/'withheld.jsonl')
    results = []
    for i in range(4):
        tape[6734][6:8] = [i & 1, i >> 1]
        results.append(influence.changes(tape))
    with (dest/'influence.json').open('x') as f:
        print(json.dumps(results, sort_keys=True, indent=2), file=f)


if __name__ == '__main__':
    assert __debug__
    if len(sys.argv) == 5 and sys.argv[1] == 'record':
        export(*map(Path, sys.argv[2:]))
    elif len(sys.argv) == 1:
        verify(HERE/'bounds')
    else:
        sys.exit('proof.py [record CONDITIONAL_RUN MATCH_MATRIX NEW_DIRECTORY]')
