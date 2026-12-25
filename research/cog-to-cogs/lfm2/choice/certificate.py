"""Leave the long draft unread. Quantify over both of its match bits.

The withheld observation is neither a completed negative nor a positive.
Test every possible value in independent copies of the same learner.
Only report a single policy when all four copies give identical actions.
Each feedback and draft perturbation also receives its own bounds.
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_choice as audit
import influence
import learn_choice as run
import preference as net
from collect import PREV, get, sha, save


def fill(tape, index):
    assert tape[6734][5:8] == [1, None, None]
    result = tape.copy()
    row = tape[6734].copy()
    row[6:8] = [index & 1, index >> 1]
    result[6734] = row
    return result


def solve(tape):
    models = [net.fit(fill(tape, k)) for k in range(4)]
    assert all(m['learned'] == models[0]['learned'] for m in models)
    return models


def propose(models, test, matrix):
    outputs = []
    for m in models:
        actions = net.decide([m['learned'], *m['shifted'], m['reversed']], [r[1:5] for r in test])
        cross = list(net.shifted_drafts(m['learned'], matrix, [r[3:5] for r in test]))
        outputs.append(dict(actions=actions, cross=cross))
    assert all(y['cross'] == outputs[0]['cross'] for y in outputs)
    for m in outputs:
        for a, b in zip(m['actions'], outputs[0]['actions'], strict=True):
            assert all((a[k] & 1) == (b[k] & 1) for k in net.BANKS)
    return outputs


def train(failed, recovery, out):
    tape = influence.known(failed, recovery)
    assert len(tape) == 7199 and sum(r[6] is not None for r in tape) == 745
    out.mkdir()
    run.write_rows(out/'withheld.jsonl', tape)
    save(out/'design.json', dict(sources=run.lock(), width=max(max(r[8:]) for r in tape),
                                proof=sha(__file__), evidence=sha(HERE/'influence.py'),
                                initial=sha(failed/'freeze.json'), recovery=sha(recovery/'recovery.json')))
    models = solve(tape)
    save(out/'possible.json', models)
    save(out/'trained.json', dict(files={p.name: sha(p) for p in out.iterdir()}))
    print('Four frozen tables', sha(out/'trained.json'), 'common policies', models[0]['learned'], flush=True)
    tests, matrix = run.observations(out)
    run.write_rows(out/'validation.jsonl', tests)
    save(out/'choices.json', propose(models, tests, matrix))
    save(out/'committed.json', dict(files={p.name: sha(p) for p in out.iterdir()}))
    print('Sealed decisions', sha(out/'committed.json'))


def score(out):
    run.verify(out, 'committed.json')
    assert get(out/'design.json')['proof'] == sha(__file__)
    assert get(out/'design.json')['evidence'] == sha(HERE/'influence.py')
    tape = audit.lines(out/'withheld.jsonl')
    rows, matrix = run.observations(out)
    assert rows == audit.lines(out/'validation.jsonl')
    reports = [audit.audit(fill(tape, k), rows, matrix, model, choices)
               for k, (model, choices) in enumerate(zip(get(out/'possible.json'), get(out/'choices.json'), strict=True))]
    for k in net.BANKS:
        assert all(r['metrics']['all'][k] == reports[0]['metrics']['all'][k] for r in reports)
        print(k, reports[0]['metrics']['all'][k], 'ceiling', reports[0]['controls'][k]['ceiling'])
        print('Shifted feedback range by match pair',
              [(r['controls'][k]['shifted_rewards']['minimum'],
                r['controls'][k]['shifted_rewards']['maximum']) for r in reports])
    save(out/'results.json', dict(committed=sha(out/'committed.json'), cases=reports))


if __name__ == '__main__':
    assert __debug__
    if sys.argv[1] == 'train':
        train(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == 'score':
        score(Path(sys.argv[2]))
