"""Post-run explanation of the compact reader using integer feature counts."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recount import HERE, model, receipt
from prefix import ABSENT, build, digest, load, normalize, replies, save
from attention import Evidence, candidates, gap


def sentences(mem, question, turn, prior, lexical):
    # Local question IDs are only needed to run the old Python feature enumerator.
    ids = {w: i for i, w in enumerate(question, 1)}
    for choice in candidates(mem, question, turn, prior, lexical, ids):
        yield [k for k in choice if k[0] not in (4, 19, 20, 21, 22, 25, 26)]


def shape(word):
    bits = 0
    for c in word:
        bits |= 1 if "0" <= c <= "9" else 2 if "a" <= c <= "z" or ord(c) > 127 else 4
    return bits


def openings(mem, question, at):
    line = mem.lines[at]
    overlap = [i for i, word in enumerate(line) if word in question]
    kinds = [0]+list(map(shape, line))+[0]
    for j, w in enumerate(line):
        left = gap(max((k for k in overlap if k < j), default=ABSENT), j)
        right = gap(min((k for k in overlap if k > j), default=ABSENT), j)
        near = left+128*right
        flags = (j in overlap)+2*(j-1 in overlap)+4*(j+1 in overlap)
        before, kind, after = kinds[j:j+3]
        loc = j.bit_length()
        yield [(4, kind, 0), (5, before+8*kind+64*after, 0), (6, flags, 0),
               (7, loc, 0), (8, (len(line)-j-1).bit_length(), 0), (9, left, 0),
               (10, right, 0), (11, near, 0), (26, kind, flags), (27, near, flags),
               (28, mem.w[w], 0), (30, flags, loc), (31, len(w).bit_length(), 0), (32, flags & 1, 0)]


def learn(row, path):
    mem = Evidence(row["story"])
    q = build.tokens(row["questions"][1])
    answer, = build.tokens(row["answers"]["input_text"][1])
    at = next(i for i, line in enumerate(mem.lines) if answer in line)
    steps = (list(sentences(mem, q, 0, ABSENT, mem.prompt(q)[0])), list(openings(mem, q, at)))
    banks = model(path)[1]
    learned = []
    for options, target, bank in zip(steps, (at, mem.lines[at].index(answer)), (banks[0], banks[2]), strict=True):
        weights = Counter(options[target])
        weights.subtract(options[0])
        raw = {(k << 56)+(x << 28)+y: v for (k, x, y), v in weights.items() if v}
        assert sorted(raw.items()) == bank
        learned.append(weights)
    return learned


def rank(features, weights):
    options = list(features)
    scores = [sum(weights[k] for k in row) for row in options]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    winner = order[0]

    def votes(i):
        return [(k[0], weights[k]) for k in options[i] if weights[k]]

    trace = dict(choice=winner+1, score=scores[winner], tied=scores.count(scores[winner]) > 1,
                 votes=votes(winner))
    if len(order) > 1:
        j = order[1]
        trace.update(runner=j+1, next_score=scores[j], next_votes=votes(j))
    return winner, trace


def trace(b, out, path):
    parent = load(path)
    assert parent["scorer"] == digest(HERE/"recount.py")
    assert receipt(b, out) == parent["receipt"]
    logs = out/"logs"
    focus, start = learn(build.dataset(b, "train")[0], logs/"compact.model")
    rows = build.dataset(b, "validation")
    example, = load(HERE.parent/"results.json")["witness"]["examples"]
    results = {}
    for mode in ("reset", "normal"):
        counts, examples = Counter(), []
        stream = replies(logs/f"compact-{mode}.bin")
        for idx, row in enumerate(rows, 1):
            mem, prior = Evidence(row["story"]), ABSENT
            for t, text in enumerate(row["questions"]):
                q = build.tokens(text)
                lexical = mem.prompt(q, "reset" if mode == "reset" else "full")[0]
                last, turn = (ABSENT, 0) if mode == "reset" else (prior, t)
                at, attention = rank(sentences(mem, q, turn, last, lexical), focus)
                j, opening = rank(openings(mem, q, at), start)
                word = mem.lines[at][j]
                assert next(stream) == (at, 0, ABSENT, (j,), [word])
                prior = at
                mem.reply([word])
                hit = normalize(word) == normalize(row["answers"]["input_text"][t])
                counts["turns"] += 1
                counts["exact"] += hit
                counts["lexical_same"] += lexical == at
                counts["exact_lexical_same"] += hit and lexical == at
                counts["attention_tie"] += attention["tied"]
                counts["opening_tie"] += opening["tied"]
                counts["exact_both_unique"] += hit and not (attention["tied"] or opening["tied"])
                if idx == example["story"] and t+1 in example["turns"]:
                    examples.append(dict(story=idx, turn=t+1, exact=hit, attention=attention,
                                         lexical=lexical+1 if lexical != ABSENT else None, opening=opening))
        assert next(stream, None) is None
        assert all(counts[k] == parent["results"]["compact"][mode][k] for k in ("exact", "turns"))
        results[mode] = dict(counts, examples=examples)
    return dict(parent=digest(path), results=results,
                sources=build.sources([HERE/"trace.py", HERE.parents[1]/"attention.py",
                                       HERE.parents[2]/"audit.py"]))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB trace.py BUILD_ROOT CAPTURE RESULT NEW_TRACE")
    root, folder, parent, dest = [Path(p).resolve() for p in sys.argv[1:]]
    result = trace(root, folder, parent)
    save(dest, result)
    print(result["results"]["reset"], digest(dest))
