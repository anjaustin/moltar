"""Hindsight diagnostic after freezing answer selection. No new reader or prompts.

Can the two trained alternatives be supplemented by a contiguous run of
tokens which LFM2 and the supplied passage share? Compare every run with
only runs that cannot extend in either direction at this alignment. Use
the reader's existing tokens and score an intact interval as a complete
reader reply. Normalize only after forming an alternative.
"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_choice as check
import learn_choice as run
from score_direct import normalize


def score(tokens):
    return normalize(' '.join(tokens))


def starts(seq):
    postings = defaultdict(list)
    for i, w in enumerate(seq):
        postings[w].append(i)
    return postings


def runs(doc, draft):
    # Streaks along the diagonals of the equality matrix. A shared interval
    # is precisely a nonempty subinterval of at least one complete streak.
    post = starts(doc)
    for j, w in enumerate(draft):
        for i in post[w]:
            if i and j and doc[i-1] == draft[j-1]:
                continue
            n = 1
            while i+n < len(doc) and j+n < len(draft) and doc[i+n] == draft[j+n]:
                n += 1
            yield draft[j:j+n]


def intervals(seq):
    return {seq[i:j] for i in range(len(seq)) for j in range(i+1, len(seq)+1)}


def minimum(seq, target):
    # Independent test of existence. Clean one token at a time. Because
    # the reader inserts spaces, a clean word cannot cross a token boundary.
    unit = [normalize(w) for w in seq]
    assert all(len(w.split()) <= 1 for w in unit)
    assert ' '.join(w for w in unit if w) == score(seq)
    if not target:
        return {(a,) for a, b in zip(seq, unit, strict=True) if not b}
    indices = [i for i, w in enumerate(unit) if w]
    n = len(target.split())
    words = [unit[i] for i in indices]
    return {seq[indices[j]:indices[j+n-1]+1] for j in range(len(indices)+1-n)
            if ' '.join(words[j:j+n]) == target}


def analyze(out, dest):
    report = run.get(out/'results.json')
    assert report['committed'] == run.sha(out/'committed.json')
    run.verify(out, 'committed.json')
    original = run.get(run.PREV/'evidence.json')
    assert run.sha(run.QA/'raw') == run.get(run.QA/'sealed.json')['files']['raw']
    assert run.sha(run.QA/'sealed.json') == original['summaries']['coqa-first-01/sealed.json']
    table = run.src.vocab()
    data = run.src.build.dataset(run.B, 'validation')
    raw = check.lines(run.QA/'raw')
    counts = defaultdict(Counter)
    sizes = defaultdict(list)
    # Each bit represents a question whose passage contains that precise
    # reference-bearing sequence. Reuse it for all draft shifts below.
    targets = defaultdict(int)
    drafts = []
    observed = []
    for i, (row, trace, known) in enumerate(zip(data, raw, check.grades(), strict=True)):
        assert i == known[0] == trace[0]
        ids = [v[1] for v in trace[2]['full']]
        assert [t for t in ids if table[t][0]] == [7] and ids[-1] == 7
        text = b''.join(table[k][1] for k in ids[:-1]).decode()
        doc = tuple(run.src.build.tokens(row['story']))
        draft = tuple(run.src.build.tokens(text))
        target = normalize(row['answers']['input_text'][0])
        left, right = minimum(doc, target), minimum(draft, target)
        drafts.append(draft)
        for seq in left:
            targets[seq] |= 1 << i
        complete = set(runs(doc, draft))
        shared = {v for seq in complete for v in intervals(seq)}
        legal = {score(v) for v in shared}
        maximal = {score(v) for v in complete}
        assert (target in legal) == bool(left & right)
        assert bool(right) == any(score(v) == target for v in intervals(draft))
        assert maximal <= legal
        ok = any(known[3:5])
        observed.append(target in legal)
        for group in ('all', 'either' if ok else 'neither'):
            c = counts[group]
            c['questions'] += 1
            c['source_interval'] += bool(left)
            c['draft_interval'] += bool(right)
            c['both_separately'] += bool(left and right)
            c['shared_interval'] += target in legal
            c['maximal_shared'] += target in maximal
            c['needs_boundary'] += target in legal and target not in maximal
            c['no_target_text'] += not target
            for name, pool in (('any', legal), ('maximal', maximal)):
                sizes[group+'_'+name].append(len(pool))
                if target in pool:
                    sizes[group+'_'+name+'_when_available'].append(len(pool))
    reports = report['cases'] if 'cases' in report else [report['report']]
    assert reports and all(counts['neither']['questions'] == case['neither'] for case in reports)
    shifts = [0]*len(data)
    for j, draft in enumerate(drafts):
        mask = 0
        for seq in intervals(draft):
            mask |= targets.get(seq, 0)
        assert observed[j] == ((mask >> j) & 1)
        while mask:
            bit = mask & -mask
            i = bit.bit_length()-1
            shifts[(j-i) % len(data)] += 1
            mask ^= bit
    assert shifts[0] == counts['all']['shared_interval']
    sizes = {name: dict(n=len(v), minimum=min(v), median=median(v), maximum=max(v))
             for name, v in sizes.items()}
    result = dict(code=run.sha(__file__), parent=run.sha(out/'results.json'),
                  original=run.sha(run.QA/'sealed.json'), counts=counts, distinct_normalized=sizes,
                  other_drafts=check.distribution(shifts[1:], shifts[0]))
    run.save(dest, result)
    print('Interval availability', dict(counts))
    print('Distinct normalized alternatives', sizes)
    print('Shared scoring against other drafts', result['other_drafts'])


if __name__ == '__main__':
    assert __debug__
    analyze(*map(Path, sys.argv[1:]))
