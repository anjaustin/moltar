"""After prediction, reconstruct each intact phrase and grade the complete reply."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learn_interval as run
from score_direct import normalize, f1
import spans


def grade(out, export):
    run.previous.verify(out, 'committed.json')
    run.previous.verify(out, 'trained.json')
    assert run.sources() == run.load(out/'design.json')['sources']
    actions = run.lines(out/'actions.jsonl')
    _, drafts = run.validation()
    validation = run.src.build.dataset(run.B, 'validation')
    known = run.recount.grades()
    results = []
    for i, (case, row, (pair, ends)) in enumerate(zip(
            actions, validation, run.src.candidates(validation, 'free'), strict=True)):
        assert case[0] == i and ends == [1, 1]
        doc, _ = run.inputs(row)
        draft = drafts[i]
        target = normalize(row['answers']['input_text'][0])
        assert target
        for k, c in enumerate(pair):
            text = normalize(' '.join(c))
            assert (text == target, f1(text, target)) == (known[i][3+k], known[i][5+k])
        complete = set(spans.runs(doc, draft))
        shared = {v for u in complete for v in spans.intervals(u)}
        assert shared and len(shared) <= case[2]
        available = int(any(spans.score(s) == target for s in shared))
        maximal = int(any(spans.score(s) == target for s in complete))
        marks = []
        for tag, (_, addr) in zip(run.recount.ARMS, case[3], strict=True):
            seq = drafts[(i+1) % len(drafts)] if tag == 'other' else draft
            if addr is None:
                assert tag == 'other' and not (set(doc) & set(seq))
                marks.append([0, 0.0])
                continue
            a, b = addr
            assert 0 <= a < b <= len(seq)
            words = seq[a:b]
            if tag == 'other':
                assert any(doc[j:j+len(words)] == words for j in range(len(doc)))
            elif tag != 'draft_only':
                assert words in shared
            if tag == 'maximal':
                assert words in complete
            if tag == 'longest':
                assert len(words) == max(map(len, complete))
            text = normalize(' '.join(words))
            marks.append([int(text == target), f1(text, target)])
        results.append([i, available, maximal, marks])
    report = run.recount.evaluate(actions, results)
    assert run.sources() == run.load(out/'design.json')['sources']
    run.previous.verify(out, 'committed.json')
    run.write_rows(out/'grades.jsonl', results)
    public = ('design.json', 'trained.json', 'training.jsonl', 'committed.json', 'actions.jsonl', 'grades.jsonl')
    run.save(out/'results.json', dict(files={k: run.sha(out/k) for k in public}, report=report))
    export.mkdir()
    for name in (*public, 'results.json'):
        with (export/name).open('xb') as f:
            f.write((out/name).read_bytes())
    run.recount.verify(export)
    print('Results:', run.sha(out/'results.json'))


if __name__ == '__main__':
    assert __debug__
    grade(*map(Path, sys.argv[1:]))
