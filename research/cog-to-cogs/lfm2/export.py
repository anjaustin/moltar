"""Export the sealed local experiment without raw prompts, drafts, weights or device state."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / 'build/cog-to-cogs/lfm2-reader-01'
SEAL = '58c87b54180f39ecd43ebc3e25daa8c7f08f29767f73eb71af0b80f7a2081ae4'
SUMMARIES = """
standalone.json joint.json cross-live.json follow/results.json together/results.json
merge-01/results.json merge-01/disagreement.json nearest-01/results.json
arm-build-01/results.json arm-build-01/delay.json arm-build-01/authority.json arm-build-01/qualified.json
mac-build-01/results.json mac-build-01/delay.json mac-build-01/authority.json mac-build-01/qualified.json
address-01/results.json reference-01/counts.json reference-01/bounds.json reference-01/starts.json
reference-01/first_controls.json coqa-first-01/results.json coqa-bound-01/results.json
carry-01/results.json carry-01/paths.json carry-01/identical.json matches-01/coverage.json
matches-01/findings.json matches-01/retained.json opening/results.json opening/proximity.json
opening/training-overlap.json opening/real-locations.json alignment/row-separation.json
recomputed/checked.json replayed-follow/verified.json
""".split()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def observations():
    """Only case indices, decisions, grades and clocks leave the local tree."""
    for folder, tag in [('arm-build-01', 'phone'), ('mac-build-01', 'host')]:
        for x in read(RUN / folder / 'graded.json'):
            t = x['times']
            yield [tag, x['panel'], x['group'], x['form'], x['before'], x['after'],
                   t['plain'], t['switched'], t['opening'], t['retrieval']]
    left, right = (read(RUN / k / 'graded.json') for k in ('follow', 'together'))
    merged = read(RUN / 'merge-01/sealed.json')
    traces = RUN / 'merge-01/traces'
    assert sha(traces) == merged['files']['traces']
    event = {(k, i): seq for k, i, m, _, seq in map(json.loads, traces.read_bytes().splitlines())
             if m == 'event'}
    assert len(event) == len(left) == len(right) == 1868
    for (k, i, a), (j, n, b) in zip(left, right, strict=True):
        assert (k, i) == (j, n) and a['full'] == b['full']
        options = [a['full'], b['focused'], a['opening'], a['follow'], b['together']]
        flags = [v['grade'] == 'S' for v in options]
        winners = {v['grade'] == 'S' for v in options[-2:] if v['ids'] == event[k, i]}
        assert len(winners) == 1
        yield ['initial', k, i, *flags, winners.pop()]

    sys.path.insert(0, str(RUN))
    import whole_score as s
    matrix = read(RUN / 'whole-01/outputs.json')
    for i, ((pair, _), ref) in enumerate(zip(s.rows(), s.w.A.build.dataset(s.B, 'validation'), strict=True)):
        target = s.normalize(ref['answers']['input_text'][0])
        results = [s.normalize(' '.join(c)) for c in pair]
        a, b = [(v >> i) & 1 for v in matrix[i][:2]]
        yield ['coqa', i, a, b, *(v == target for v in results), *(s.f1(v, target) for v in results),
               len(pair[1]) < len(pair[0])]


def export(out):
    assert sha(RUN / 'evidence.json') == SEAL
    index = read(RUN / 'evidence.json')
    for kind in ('sources', 'summaries'):
        assert all(sha(RUN / k) == h for k, h in index[kind].items())
    out.mkdir()
    for k in ['evidence.json', *index['sources'], *SUMMARIES]:
        dest = out / k
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            f.write((RUN / k).read_bytes())
    with (out / 'outcomes.jsonl').open('x') as f:
        for row in observations():
            print(json.dumps(row, separators=(',', ':')), file=f)
    for name, key in [('results', 'items'), ('paired', 'examples')]:
        record = read(RUN / 'whole-01' / (name + '.json'))
        del record[key]
        with (out / ('whole-' + name + '.json')).open('x') as f:
            print(json.dumps(record, sort_keys=True, indent=2), file=f)
    print('Exported', sum(x.is_file() for x in out.rglob('*')), 'files to', out)


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 2:
        sys.exit('export.py NEW_DIRECTORY')
    export(Path(sys.argv[1]))
