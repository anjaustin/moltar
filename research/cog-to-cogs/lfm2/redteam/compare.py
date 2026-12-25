"""Grade the separately sealed matched control and recount it without model files."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recount_red as r
from independent import read, rows, save, sha


def compare(base, extra):
    main = rows(base/'decisions.jsonl')
    choices = rows(extra/'decisions.jsonl')
    grades = rows(extra/'grades.jsonl')
    original = rows(base/'grades.jsonl')
    outputs = {k: [] for k in ('joint', 'intact', 'intact_alone', 'matched', 'matched_alone')}
    for i, ((j, signal, actions), (k, route, addr), (a, proposal), (b, _, _, marks)) in enumerate(
            zip(main, choices, grades, original, strict=True)):
        assert i == j == k == a == b
        assert route == r.path(signal, addr) == actions[r.ARMS.index('draft_only')][0]
        assert (addr is None) == (proposal == r.MISS)
        r.verify_marks([proposal])
        if addr == actions[r.ARMS.index('draft_only')][1]:
            assert proposal[1:] == marks[3+r.ARMS.index('draft_only')][1:]
        outputs['joint'].append(marks[signal[-1]] if signal else r.MISS)
        for tag, when, reply in [('intact', actions[0][0], marks[3]), ('matched', route, proposal)]:
            outputs[tag+'_alone'].append(reply)
            outputs[tag].append(r.MISS if when < 0 else marks[when] if when < 2 else reply)
    pairs = [(i,j) for i,j,_ in rows(base/'cross.jsonl')]
    clean = clean_rows(base)
    panels = {}
    report = {}
    if pairs:
        paired, extended = zip(*pairs)
        extras = set(extended)
        panels['originals'] = [i for i in range(len(main)) if i not in extras]
        panels.update(paired=paired, extended=extended)
        for tag, chosen in [('pairs', pairs), ('filtered', [(i,j) for i,j in pairs if i in clean and j in clean])]:
            report[tag] = dict(n=len(chosen), scores=r.both(chosen, outputs))
    else:
        panels['coqa'] = range(len(main))
        panels['coqa_filtered'] = sorted(clean)
    report['sections'] = {k: r.stats(v, outputs) for k, v in panels.items()}
    for name, section in report['sections'].items():
        old = read(base/'report.json')['report']['sections'][name]
        assert old['n'] == section['n']
        for k in ('intact', 'joint', 'intact_alone'):
            assert old['scores'][k] == section['scores'][k]
    return report


def clean_rows(base):
    return {i for i, z in enumerate(rows(base/'overlaps.jsonl')) if r.clean(z)}


def verify(base, extra):
    result = read(extra/'report.json')
    assert sha(base/'report.json') == result['parent']
    assert sha(Path(__file__)) == result['code']
    assert all(sha(extra/k) == v for k,v in result['files'].items())
    lock = read(extra/'frozen.json')['lock']
    assert sha(HERE/'ADDITIONAL.md') == lock['amendment'] and sha(HERE/'matched.py') == lock['program']
    assert lock['parent'] == read(base/'frozen.json')['parent']
    receipt = read(extra/'committed.json')
    assert sha(base/'committed.json') == receipt['parent']
    assert sha(extra/'frozen.json') == receipt['model']
    assert sha(extra/'decisions.jsonl') == receipt['decisions']
    report = compare(base, extra)
    assert report == result['report']
    for name, section in report['sections'].items():
        print(name, section['n'], {k: v['exact'] for k,v in section['scores'].items()})
    if 'pairs' in report:
        print('Both correct:', {k: v['both'] for k,v in report['pairs']['scores'].items()})


def grade(base, model, predictions, extra, source=None):
    import matched
    import grade_red as grader
    from challenge import old, write_rows
    code = sha(Path(__file__))
    assert read(base/'design.json')['upstream'] == sha(source/'sealed.json' if source else old.QA/'sealed.json')
    old.previous.verify(base, 'committed.json')
    old.previous.verify(model, 'frozen.json')
    assert read(model/'frozen.json')['lock'] == matched.design()
    receipt = read(predictions/'committed.json')
    assert sha(base/'committed.json') == receipt['parent'] and sha(model/'frozen.json') == receipt['model']
    assert sha(predictions/'decisions.jsonl') == receipt['decisions']
    items, pairs = matched.probes.inputs(source)
    refs = grader.references(source, pairs)
    judges = {}
    for i,j in pairs.items():
        short = items[i][0]
        judges[i] = judges[j] = grader.Scoring(refs[i], short, items[j][0][len(short):])
    # Recreate the main run's normalized IDs for comparison with either
    # reader, including answers shared across the two sides of a pair.
    actions = rows(base/'decisions.jsonl')
    for (i, _, plans), (idx, _, _, marks), item in zip(actions, rows(base/'grades.jsonl'), items, strict=True):
        assert i == idx
        doc, _, draft, pair, raw, _ = item
        if i not in judges:
            judges[i] = grader.Scoring(refs[i], doc, ())
        judge = judges[i]
        check = [judge.mark(x) for x in pair]+[judge.mark(draft, raw)]
        check.extend(judge.mark(grader.extract(draft, doc, addr, arm == 'draft_only'))
                     for arm, (_, addr) in zip(r.ARMS, plans, strict=True))
        assert check == marks
    grades = []
    for (idx, route, addr), (i, signal, _), item in zip(rows(predictions/'decisions.jsonl'), actions,
            items, strict=True):
        assert i == idx == len(grades) and route == r.path(signal, addr)
        grades.append([i, judges[i].mark(grader.extract(item[2], item[0], addr, free=True))])
    extra.mkdir(parents=True)
    for path in (model/'frozen.json', predictions/'committed.json', predictions/'decisions.jsonl'):
        with (extra/path.name).open('xb') as f:
            f.write(path.read_bytes())
    write_rows(extra/'grades.jsonl', grades)
    report = compare(base, extra)
    assert sha(Path(__file__)) == code
    save(extra/'report.json', dict(code=code, parent=sha(base/'report.json'),
         files={p.name: sha(p) for p in extra.iterdir()}, report=report))
    verify(base, extra)


if __name__ == '__main__':
    assert __debug__
    if len(sys.argv) > 1:
        grade(*map(Path, sys.argv[1:]))
    else:
        for panel in ('coqa', 'external'):
            verify(HERE/panel, HERE/'supplement'/panel)
