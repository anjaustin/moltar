"""Measure exposure to CoQA training questions and passages with no answer columns."""
from collections import defaultdict, Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from independent import coqa, units, save, sha
import challenge


def shingles(tokens):
    return {tokens[i:i+5] for i in range(len(tokens)-4)}


def measure():
    valid = coqa('validation', answers=False)
    data, _ = challenge.data()
    examples = [(r['story'], r['questions'][0]) for r in valid]
    examples.extend((r['context'], r['question']) for r in data)
    words = [units(s) for s, q in examples]
    queries = [units(q) for s, q in examples]
    features = [shingles(x) for x in words]
    by_feature = defaultdict(list)
    for i, cells in enumerate(features):
        assert cells
        for gram in cells:
            by_feature[gram].append(i)
    largest = [0]*len(examples)
    raw, stories, questions, exact_pairs = set(), set(), set(), set()
    for r in coqa('train', answers=False):
        raw.add(r['story'])
        tokens = units(r['story'])
        stories.add(tokens)
        for question in r['questions']:
            q = units(question)
            questions.add(q)
            exact_pairs.add((tokens, q))
        hits = Counter(i for g in shingles(tokens) for i in by_feature.get(g, ()))
        for i, n in hits.items():
            largest[i] = max(n, largest[i])
    records = [[int(s in raw), int(tokens in stories), int(query in questions),
                int((tokens, query) in exact_pairs), hits, len(f)]
               for (s, _), tokens, query, hits, f in zip(examples, words, queries, largest, features, strict=True)]
    return dict(code=sha(Path(__file__)), coqa=records[:len(valid)], external=records[len(valid):])


if __name__ == '__main__':
    assert __debug__
    result = measure()
    save(Path(sys.argv[1]), result)
    for tag in ('coqa', 'external'):
        sample = result[tag]
        print(tag, len(sample), 'exact passage / token passage / question / both',
              [sum(r[i] for r in sample) for i in range(4)],
              '>=80% 5-gram containment', sum(5*r[4] >= 4*r[5] for r in sample))
