"""Measure the direction of wider evidence while the complete local wording agrees."""
from array import array
from collections import Counter, defaultdict
from fractions import Fraction
from math import fsum, log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import ABSENT, Cache, Index, Training, topic, write_receipt


def match(data, paragraph):
    # Work on exact bytes of the ID slices, including the left separator.
    # Commit each prefix match before advancing past its next unit.
    waiting, pairs = {}, defaultdict(list)
    for i, row in enumerate(data.rows):
        raw, used = memoryview(array("I", row)), set()
        start, cut = 0, None
        for t in range(len(row)):
            if cut is not None and t-cut >= 3:
                key = bytes(raw[cut:t])
                if key not in used:
                    used.add(key)
                    if key in waiting:
                        j, s, a = waiting.pop(key)
                        assert j < i
                        pairs[j].append((a, s, i, t, start, cut))
                    else:
                        waiting[key] = i, start, t
            if row[t] in data.sent:
                if paragraph:
                    cut = t
                else:
                    start, cut = t+1, None
            elif not paragraph and row[t] in data.frag:
                cut = t
    return pairs, len(waiting)


def winning(db, prefix):
    cache = Cache(db)
    for x in prefix:
        cache.append(x)
    r = cache.winner
    if r == ABSENT:
        return r, 0, set()
    supported = set(db.rows[r])
    assert cache.peak == sum(db.weight(k) for k in supported & set(prefix))
    return r, cache.peak, supported


def summary(hist):
    n = sum(hist.values())
    slope = Fraction(sum(d*h for d, h in hist.items()), 2)
    bits = fsum(h*(1-log2(1+2**(-d))) for d, h in hist.items())
    return dict(pairs=n, own=hist[1]+hist[2], swapped=hist[-1]+hist[-2], tied=hist[0],
                differences={str(d): hist[d] for d in range(-2, 3)}, slope_at_zero=str(slope),
                bits_saved_at_one=bits, squared_d=sum(d*d*h for d, h in hist.items()))


def comparison(data, paragraph):
    jobs, unpaired = match(data, paragraph)
    db = Index(len(data.words))
    log = memoryview(data.log.read_bytes()).cast("I")
    all_pairs, novel, exclude = Counter(), Counter(), Counter()
    offset, matched = 0, 0
    examples = {}
    for i, row in enumerate(data.rows):
        for t, start, j, u, other_start, cut in sorted(jobs.get(i, ())):
            matched += 1
            second = data.rows[j]
            assert row[t-(u-cut):t] == second[cut:u] and u-cut >= 3
            y, z = row[t], second[u]
            if y == z:
                exclude["same_target"] += 1
                continue
            if not (topic.is_word(y, data.words) and topic.is_word(z, data.words)):
                exclude["nonletter"] += 1
                continue
            if not (db.visits[y] and db.visits[z]):
                exclude["unknown_at_first_clock"] += 1
                continue
            if not {y, z}.isdisjoint(row[:t]) or not {y, z}.isdisjoint(second[:u]):
                exclude["available_for_copying"] += 1
                continue
            a, ap, left = winning(db, row[start:t])
            b, bp, right = winning(db, second[other_start:u])
            if paragraph:
                loc = 10*(offset+t)
                assert (ap, a) == tuple(log[loc:loc+2])
            d = (y in left)+(z in right)-(z in left)-(y in right)
            all_pairs[d] += 1
            x = row[t-1]
            if db.visits[x] and db.succ[x].isdisjoint((y, z)):
                novel[d] += 1
            direction = "own" if d > 0 else "swapped"
            if d and direction not in examples:
                examples[direction] = dict(rows=[i+1, j+1], offsets=[t, u], local=[data.words[k] for k in second[cut:u]],
                                           actual=[data.words[y], data.words[z]], difference=d,
                                           winners=[r+1 if r != ABSENT else None for r in (a, b)],
                                           peaks=[ap, bp], membership=[[y in r, z in r] for r in (left, right)])
        db.close(row)
        offset += len(row)+1
    assert matched == sum(all_pairs.values())+sum(exclude.values()) and 10*offset == len(log)
    return dict(before_filter=matched, leftover_positions=unpaired, excluded=exclude,
                eligible=summary(all_pairs), unseen_successors=summary(novel), examples=examples)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB exchange.py BUILD_ROOT NEW_RECEIPT")
    data = Training(Path(sys.argv[1]))
    results = {}
    for paragraph, name in ((True, "row_given_sentence"), (False, "sentence_given_fragment")):
        results[name] = comparison(data, paragraph)
        print(name, results[name], flush=True)
    write_receipt(Path(sys.argv[2]), data, __file__, **results)
