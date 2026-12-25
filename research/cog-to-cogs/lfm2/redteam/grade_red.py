"""Open the answer column after commitment; grade from text and export numeric evidence."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probes
import independent as check
import recount_red as recount
from challenge import data, integrity, DATA, HASH, old, sha, load, lines, save, write_rows
from score_direct import normalize, f1


def references(source, pairs):
    if source is None:
        return [[r['answers']['input_text'][0]] for r in check.coqa('validation')]
    import pyarrow.parquet as pq
    assert sha(DATA) == HASH
    meta, verified = data()
    assert verified == pairs
    answer_data = pq.read_table(DATA, columns=['id', 'answers']).to_pylist()
    targets = []
    for row, answer in zip(meta, answer_data, strict=True):
        assert row['id'] == answer['id'] and answer['answers']['text']
        targets.append(answer['answers']['text'])
    assert all(targets[i] == targets[j] for i, j in pairs.items())
    return targets


class Scoring:
    """An ID compares normalized outputs only within the same question."""
    def __init__(self, targets, short, suffix):
        self.raw = targets
        self.refs = [normalize(v) for v in targets]
        self.literal = {check.units(v) for v in targets}
        self.ids = {'': 0}
        self.short, self.suffix = short, suffix

    def mark(self, units, text=None):
        if units is None:
            return recount.MISS
        if text is None:
            text = ' '.join(units)
        result = normalize(text)
        exact = int(result in self.refs)
        first = int(result == self.refs[0])
        best = max(f1(result, r) for r in self.refs)
        alternative = [check.score(text, r) for r in self.raw]
        assert exact == max(a for a,b in alternative) and first == alternative[0][0]
        assert best == max(b for a,b in alternative)
        key = self.ids.setdefault(result, len(self.ids))
        exclusive = bool(units and self.suffix and check.available(self.suffix, units)
                         and not check.available(self.short, units))
        return [key, exact, first, int(units in self.literal), best, int(exclusive)]


def shared(story, draft, refs):
    if draft is None:
        return 0
    return int(any(check.clean(' '.join(draft[a:b])) in refs
                   for a, b, _ in check.spans(story, draft)))


def extract(draft, doc, addr, free=False):
    if addr is None:
        return None
    a, b = addr
    assert 0 <= a < b <= len(draft)
    result = draft[a:b]
    assert free or check.available(doc, result)
    return result


def check_signal(draft, readers, signal):
    if draft is None or None in readers:
        assert signal is None
        return
    assert signal[:2] == [check.available(draft, candidate) for candidate in readers]
    assert signal[2:4] == [len(words) for words in readers]


def evaluate(models, path, overlap, export, source=None):
    root = old.previous.verify(path, 'committed.json')
    design = load(path/'design.json')
    assert design['code'] == probes.provenance() and design['trained'] == sha(models/'frozen.json')
    assert load(models/'frozen.json')['parent'] == integrity()
    assert design['upstream'] == sha(source/'sealed.json' if source else probes.src.QA/'sealed.json')
    assert list(recount.ARMS) == design['arms']
    assert load(overlap)['code'] == sha(HERE/'overlap.py')
    exposure = load(overlap)['external' if source else 'coqa']
    stream, pairs = probes.inputs(source)
    actions = lines(path/'decisions.jsonl')
    crosses = lines(path/'cross.jsonl')
    assert len(stream) == len(actions) == design['n']
    assert [(i,j) for i,j,_ in crosses] == sorted(pairs.items())
    code = {k: sha(HERE/k) for k in ('grade_red.py', 'recount_red.py', 'overlap.py')}
    # No score was supplied to a model or used to decide a route.
    refs = references(source, pairs)
    scores = {}
    for i, j in pairs.items():
        short = stream[i][0]
        extended = stream[j][0]
        assert extended[:len(short)] == short
        scores[i] = scores[j] = Scoring(refs[i], short, extended[len(short):])
    grades = []
    for (i, signal, choices), item, targets in zip(actions, stream, refs, strict=True):
        assert i == len(grades)
        doc, _, draft, readers, raw, _ = item
        check_signal(draft, readers, signal)
        if i not in scores:
            scores[i] = Scoring(targets, doc, ())
        judge = scores[i]
        marks = [judge.mark(r) for r in readers]+[judge.mark(draft, raw)]
        for k, (which, addr) in zip(recount.ARMS, choices, strict=True):
            assert which == recount.path(signal, addr)
            answer = extract(draft, doc, addr, k == 'draft_only')
            marks.append(judge.mark(answer))
        grades.append([i, len(targets), shared(doc, draft, judge.refs), marks])
    mixed = []
    for i, j, offers in crosses:
        outcomes = []
        for bits, (signal, route, addr) in enumerate(offers):
            draft = stream[j if bits & 4 else i][2]
            doc = stream[j if bits & 2 else i][0]
            pair = stream[j if bits & 1 else i][3]
            check_signal(draft, pair, signal)
            assert route == recount.path(signal, addr)
            answer = (None if route == -1 else pair[route] if route < 2 else extract(draft, doc, addr))
            outcomes.append(scores[i].mark(answer))
        mixed.append([i, j, outcomes, int(stream[i][5] != stream[j][5])])
    report = recount.summary(actions, grades, crosses, mixed, exposure)
    assert root == old.previous.verify(path, 'committed.json')
    assert all(sha(HERE/k) == h for k, h in code.items())
    export.mkdir()
    for k in ('design.json', 'decisions.jsonl', 'cross.jsonl', 'committed.json', 'frozen.json'):
        with (export/k).open('xb') as f:
            f.write(((models if k == 'frozen.json' else path)/k).read_bytes())
    for k, obj in [('grades',grades), ('mixed',mixed), ('overlaps',exposure)]:
        write_rows(export/(k+'.jsonl'), obj)
    save(export/'report.json', dict(files={p.name: sha(p) for p in export.iterdir()},
         code=code, report=report, source=load(source/'sealed.json')['counts'] if source else 'CoQA'))
    recount.verify(export)
    print('Report', sha(export/'report.json'))


if __name__ == '__main__':
    assert __debug__
    evaluate(*map(Path, sys.argv[1:]))
