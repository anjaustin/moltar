"""Conditional codelengths for the *same* future-set proposals at four horizons."""
from collections import Counter
from hashlib import sha256
from math import fsum, log2
from pathlib import Path
from struct import Struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import Index, Training, write_receipt

NAMES = ("row", "sentence", "fragment", "word", "joint")
BANDS = ("absent", "later_row", "later_sentence", "later_fragment", "now")
# Four times the prior cumulative masses: never, later row, later
# sentence, later fragment each have mass 1/4; now has mass 1.
PRIOR = (8, 7, 6, 5, 4)
EMPTY = (0,)*5
PACK = Struct("<30I")  # position, four keys, five tables of five counts


def check_paths(v):
    """Recover the same five leaf masses by traversing either binary tree."""
    # Forward tests: by END? by sentence end? by fragment end? now?
    n, d = 1, 1
    for i in range(1, 5):
        missed = v[i-1]-v[i]
        assert missed > 0 and v[0]*n*missed == missed*d*v[i-1]
        n *= v[i]
        d *= v[i-1]
    assert v[0]*n == d*v[4]
    # Reverse tests: now? if not, later this fragment? and so on.
    n, d = 1, 1
    for i in range(4, 0, -1):
        remaining = v[0]-(v[i+1] if i < 4 else 0)
        hit = v[i]-(v[i+1] if i < 4 else 0)
        assert hit > 0 and v[0]*n*hit == d*remaining*hit
        n *= v[0]-v[i]
        d *= remaining
    assert v[0]*n == d*(v[0]-v[1])


def forecasts(raw):
    a = [tuple(4*n+p for n, p in zip(counts, PRIOR, strict=True)) for counts in raw]
    for v in a:
        check_paths(v)
    result = {"direct_"+name: (v[4], v[0]) for name, v in zip(NAMES, a, strict=True)}
    # Each pair is (event level, conditioning table). Reassignment
    # changes the second coordinate only; every path is still nested.
    for name, path in (("row_now", ((1, 0), (4, 3))),
                       ("row_sentence_now", ((1, 0), (2, 1), (4, 3))),
                       ("aligned", ((1, 0), (2, 1), (3, 2), (4, 3))),
                       ("reassigned", ((1, 3), (2, 2), (3, 1), (4, 0)))):
        n, d, prev = 1, 1, 0
        for level, key in path:
            assert level > prev and 0 < a[key][level] < a[key][prev]
            n *= a[key][level]
            d *= a[key][prev]
            prev = level
        assert prev == 4 and 0 < n < d
        result[name] = n, d
    return result


def resolve(row, t, members, data):
    # Right-inclusive cuts. The set was fixed at t; it never changes
    # while looking for its first occurrence.
    level = 4
    for i in range(t, len(row)):
        y = row[i]
        if y in members:
            return level
        if y in data.sent:
            level = 1
        elif y in data.frag:
            level = min(level, 2)
        else:
            level = min(level, 3)
    return 0


def group(mass, scope, row, weight):
    overlap = sum(weight(u) for u in scope & row)
    return mass.bit_length() + 64*len(scope).bit_length() + 4096*overlap.bit_length()


def observations(data, counts, commitment, progress):
    log, db = data.commitments(), Index(len(data.words))
    distinct = []
    events = proposals = 0
    for i, row in enumerate(data.rows):
        prefix, sentence, fragment = set(), set(), set()
        pending = []
        x = 0
        for t in range(len(row)+1):
            peak, r, size, mass, outer, word, yes, no, hit, later = next(log)
            events += 1
            if mass:
                assert r < i and peak and db.visits[x]
                winner = distinct[r]
                s = group(mass, sentence, winner, db.weight)
                f = group(mass, fragment, winner, db.weight)
                keys = (outer, s, f, word)
                keys += (keys,)
                raw = tuple(c.get(k, EMPTY) for c, k in zip(counts, keys, strict=True))
                assert (raw[0][1], raw[0][0]-raw[0][1]) == (yes, no)
                assert (raw[3][4], raw[3][1]-raw[3][4]) == (hit, later)
                commitment.update(PACK.pack(events, *keys[:4], *raw[0], *raw[1], *raw[2], *raw[3], *raw[4]))
                proposals += 1
            # First access to the current observation. No table or earlier
            # proposal changes until the external row closes.
            if t == len(row):
                break
            y = row[t]
            if mass and db.visits[y] and y not in prefix and y not in db.succ[x]:
                members = {u for u in winner if u not in prefix and u not in db.succ[x] and db.weight(u)}
                assert len(members) == size and sum(db.frequency[u] for u in members) == mass
                pending.append((t, members, keys, raw))
            prefix.add(y)
            for scope, stops in ((sentence, data.sent), (fragment, data.frag)):
                if y in stops:
                    scope.clear()
                else:
                    scope.add(y)
            x = y
        trials = []
        for t, members, keys, raw in pending:
            level = resolve(row, t, members, data)
            trials.append((level, forecasts(raw)))
            for table, k in zip(counts, keys, strict=True):
                old = table.get(k, EMPTY)
                table[k] = tuple(n+(j <= level) for j, n in enumerate(old))
        db.close(row)
        distinct.append(prefix)
        yield trials
    assert next(log, None) is None and events == data.stats["events"]
    progress.update(events=events, nonempty_proposals=proposals)
    print("Pre-observation snapshots:", proposals, commitment.hexdigest(), flush=True)


def collect(data):
    counts = [{} for _ in NAMES]
    bands, predicted, progress = Counter(), {}, {}
    scores, paired = {}, {}
    commitment = sha256()
    comparisons = (("aligned", "direct_word"), ("aligned", "direct_joint"), ("aligned", "row_now"),
                   ("aligned", "row_sentence_now"), ("aligned", "reassigned"),
                   ("row_now", "direct_word"), ("row_sentence_now", "row_now"))
    used = 0
    for trials in observations(data, counts, commitment, progress):
        if not trials:
            continue
        used += 1
        products = {}
        for k, choices in trials:
            bands[BANDS[k]] += 1
            for name, (n, d) in choices.items():
                predicted.setdefault(name, []).append(n/d)
                n = n if k == 4 else d-n
                scores.setdefault(name, []).append(-log2(n/d))
                a, b = products.get(name, (1, 1))
                products[name] = a*n, b*d
        for a, b in comparisons:
            x, y = products[a]
            v, w = products[b]
            delta = x*w-v*y
            pair = paired.setdefault(a+"_vs_"+b, Counter())
            pair["better" if delta > 0 else "worse" if delta < 0 else "tied"] += 1
    total = sum(bands.values())
    assert (total, total-bands["absent"], bands["now"]) == tuple(
        data.stats[k] for k in ("offered", "future", "now"))
    results = {k: dict(bits=fsum(v), bits_per_proposal=fsum(v)/total, predicted_now=fsum(predicted[k]))
               for k, v in scores.items()}
    for a, b in comparisons:
        pair = paired[a+"_vs_"+b]
        assert sum(pair.values()) == used
        pair["bits_saved"] = fsum(x-y for x, y in zip(scores[b], scores[a], strict=True))
    return dict(bands=bands, proposals=total, rows=used, comparisons=paired, score=results, **progress,
                snapshots=commitment.hexdigest(), identical_factorizations=total*len(NAMES),
                classes={name: len(table) for name, table in zip(NAMES, counts, strict=True)})


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB timing.py BUILD_ROOT NEW_RECEIPT")
    data = Training(Path(sys.argv[1]))
    out = collect(data)
    write_receipt(Path(sys.argv[2]), data, __file__, **out)
    print(out)
