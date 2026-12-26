"""Rebuild the corrected sentence learner using sparse Python integers and elapsed turns."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn_direct import ABSENT, HERE, build, digest, save, sealed
from score_direct import Evidence, block, evidence, replies, vector


def checkpoint(path):
    with path.open("rb") as f:
        n, = block(f, "<I")
        words = [""]+["".join(chr(x-1) for x in vector(f)) for _ in range(n-1)]
        n, = block(f, "<I")
        answers = [vector(f) for _ in range(n)]
        n, = block(f, "<I")
        prefixes = {vector(f): block(f, "<II") for _ in range(n)}
        n, = block(f, "<Q")
        lengths = [block(f, "<II") for _ in range(n)]
        n, = block(f, "<Q")
        weights = {}
        for _ in range(n):
            address, value = block(f, "<Qq")
            field, pair = divmod(address, 2**56)
            weights[(field, *divmod(pair, 2**28))] = value
        assert len(weights) == n
    return words, answers, prefixes, lengths, weights


def gap(x, y):
    if x == ABSENT:
        return 0
    return (1 if y >= x else 34)+abs(y-x).bit_length()


def candidates(mem, q, turn, last, lexical, ids):
    width = int.bit_length
    first = ids[q[0]]
    vocab, pairs = set(q), set(zip(q, q[1:]))
    for i, line in enumerate(mem.lines):
        common = [x for x in line if x in vocab]
        mass = [mem.w[x] for x in common]
        bigrams = sum(p in pairs for p in zip(line, line[1:]))
        d, n, m = gap(last, i), width(len(common)), width(sum(mass))
        loc, size = width(i), width(len(line))
        past_q, past_a = width(mem.q[i]), width(mem.a[i])
        match = int(lexical == i)
        values = [(loc, 0), (loc, width(turn)), (d, 0), (d, first), (size, 0),
                  (n, 0), (m, 0), (max(mass, default=0), 0), (width(bigrams), 0),
                  (match, 0), (past_q, 0), (past_a, 0), (n, size), (d, n), (d, m),
                  (d, past_q), (d, past_a), (d, match), (first, match), (first, n),
                  (first, m), (first, loc), (width(len(q)), d), (gap(turn, i), 0), (first, size)]
        yield [(k, x, y) for k, (x, y) in enumerate(values, 1)]+[(26, ids[w], 0) for w in common]


def choose(options, weights):
    totals = [sum(weights.get(k, 0) for k in v) for v in options]
    return totals.index(max(totals))


def weak_target(lines, answer):
    return next((i for i, line in enumerate(lines)
                 if any(w == answer[0] and line[j:j+len(answer)] == answer
                        for j, w in enumerate(line))), ABSENT)


def rebuild(rows, folder, arm, ids, expected):
    live, accumulated, changed_at = {}, Counter(), {}
    log = replies(folder/(arm+".bin"))
    t = wins = alternatives = 0
    with (folder/(arm+".credit")).open("rb") as f:
        for row in rows:
            mem, last = Evidence(row["story"]), ABSENT
            for j, (q, y, span) in enumerate(zip(row["questions"], row["answers"]["input_text"],
                                                 evidence(row), strict=True)):
                question = build.tokens(q)
                lexical, _ = mem.prompt(question)
                options = list(candidates(mem, question, j, last, lexical, ids))
                last = choose(options, live)
                assert last == next(log)[0]
                alternatives += len(options)
                # Deliberately charge the exact alternatives just compared.
                answer = build.tokens(y)
                target = (ABSENT if span is None else span) if arm == "full" else weak_target(mem.lines, answer)
                label, _ = block(f, "<II")
                vector(f)
                count, *_ = block(f, "<5I")
                assert target == label and count == 2*int(last != target != ABSENT)
                wins += last == target
                if count:
                    for pos, sign in ((target, 1), (last, -1)):
                        for k in options[pos]:
                            old = live.get(k, 0)
                            accumulated[k] += (t-changed_at.get(k, 0))*old
                            changed_at[k] = t
                            live[k] = old+sign
                mem.reply(answer)
                t += 1
        assert not f.read(1) and next(log, None) is None
    result = {k: accumulated[k]+(t-changed_at[k])*v for k, v in live.items()}
    assert t == 108647 and result == expected
    return dict(decisions=t, correct_labelled=wins, candidates=alternatives, weights=len(result))


def replay(rows, stream, ids, weights, arm):
    decisions = 0
    for row in rows:
        mem, last = Evidence(row["story"]), ABSENT
        local = ids.copy()
        for j, text in enumerate(row["questions"]):
            q = build.tokens(text)
            for w in [q[0], *set(q).intersection(mem.w)]:
                local.setdefault(w, len(local))
            history = arm if arm in ("questions", "reset") else "full"
            lexical, _ = mem.prompt(q, history)
            if history == "reset":
                last, j = ABSENT, 0
            options = candidates(mem, q, j, last, lexical, local)
            last = lexical if arm == "lexical" else choose(options, weights)
            selected, _, cycle, _, words = next(stream)
            assert last == selected
            if cycle == ABSENT:
                mem.reply(words)
            decisions += 1
    assert next(stream, None) is None and decisions == 7983
    return decisions


def audit(b, prior, run, dest):
    from learn_direct import ARMS
    lock = sealed(b, prior, run)
    train = build.dataset(b, "train")
    validation = build.dataset(b, "validation")
    ids = {"": 0}
    for row in train:
        for w in build.tokens(row["story"]):
            ids.setdefault(w, len(ids))
        for q, a in zip(row["questions"], row["answers"]["input_text"], strict=True):
            for w in build.tokens(q)+build.tokens(a):
                ids.setdefault(w, len(ids))
    training, free = {}, {}
    for key in ("full", "answer"):
        words, _, _, _, weights = checkpoint(run/"train"/(key+".model"))
        assert list(ids) == words
        training[key] = rebuild(train, run/"train", key, ids, weights)
        for arm in ARMS:
            if (arm == "answer") == (key == "answer"):
                free[arm] = replay(validation, replies(run/"free"/(arm+".bin")), ids, weights, arm)
    assert lock == sealed(b, prior, run)
    save(dest, dict(commitments=lock, source=digest(HERE/"attention.py"), training=training, free=free))
    print(training, free)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB attention.py BUILD_ROOT PRIOR RUN NEW_RECEIPT")
    audit(*map(Path, sys.argv[1:]))
