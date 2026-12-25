"""Reveal validation references after sealing. Export only compact numeric observations."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_choice as audit
import learn_choice as run
from score_direct import f1, normalize


def score(out, export):
    run.verify(out, 'committed.json')
    rows, matrix = run.observations(out)
    assert rows == audit.lines(out/'validation.jsonl')
    references = run.src.build.dataset(run.B, 'validation')
    for i, (ref, (pair, ended), old) in enumerate(zip(
            references, run.src.candidates(references, 'free'), audit.grades(), strict=True)):
        assert all(ended) and old[0] == i
        target = normalize(ref['answers']['input_text'][0])
        for j, words in enumerate(pair):
            text = normalize(' '.join(words))
            assert (text == target) == old[3+j] and f1(text, target) == old[5+j]
    report = audit.audit(audit.lines(out/'train.jsonl'), rows, matrix, run.get(out/'tables.json'),
                         run.get(out/'decisions.json'))
    assert run.lock() == run.get(out/'design.json')['sources']
    run.verify(out, 'committed.json')
    run.save(out/'results.json', dict(committed=run.sha(out/'committed.json'), report=report))
    export.mkdir()
    for k in ('train.jsonl', 'validation.jsonl', 'design.json', 'committed.json', 'trained.json', 'results.json'):
        with (export/k).open('xb') as f:
            f.write((out/k).read_bytes())
    with (export/'matrix.json').open('xb') as f:
        f.write((run.PREV/'whole-01/outputs.json').read_bytes())
    for k, v in report['metrics']['all'].items():
        print(k, v['exact'], v['f1'], 'gained/lost vs left:', v['gains'], v['losses'])
    for k, v in report['controls'].items():
        print(k, 'ceiling', v['ceiling'], 'draft range', v['shifted_drafts']['minimum'],
              v['shifted_drafts']['maximum'], 'shuffled reward range', v['shifted_rewards']['minimum'],
              v['shifted_rewards']['maximum'])
    print('Results', run.sha(out/'results.json'))


if __name__ == '__main__':
    assert __debug__
    score(*map(Path, sys.argv[1:]))
