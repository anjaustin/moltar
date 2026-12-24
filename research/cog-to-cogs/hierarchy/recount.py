"""Recount from exclusive outcomes; separate hits and misses after seeing the totals."""
from collections import Counter
from fractions import Fraction
from math import fsum, isclose, log1p, log2, log, prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import Training, digest, load, save
from timing import BANDS, NAMES


def alternative(tables, keys):
    # Store exclusive leaf counts directly, in quarter-observation units.
    leaves = [h.get(key, (1, 1, 1, 1, 4)) for h, key in zip(tables, keys, strict=True)]
    p, s, f, w, _ = leaves
    q = {"direct_"+name: row[-1]/sum(row) for row, name in zip(leaves, NAMES, strict=True)}
    broad = 1-p[0]/sum(p)
    by_sentence = broad*(1-s[1]/sum(s[1:]))
    q["row_now"] = broad*w[4]/sum(w[1:])
    q["row_sentence_now"] = by_sentence*w[4]/sum(w[2:])
    q["aligned"] = by_sentence*(1-f[2]/sum(f[2:]))*w[4]/sum(w[3:])
    q["reassigned"] = (1-w[0]/sum(w))*(1-f[1]/sum(f[1:]))*(1-s[2]/sum(s[2:]))*p[4]/sum(p[3:])
    return q


def verify_timing(data, expected):
    n = len(data.words)
    visits, previous = [0]*n, [set() for _ in range(n)]
    closed, row_sets = 0, []
    tables = [{} for _ in NAMES]
    scores = {k: [] for k in expected["score"]}
    differences = {k: [[] for _ in BANDS] for k in ("direct_word", "row_now")}
    bands = Counter()
    log = memoryview(data.log.read_bytes()).cast("I")
    event = 0
    for row in data.rows:
        first = {row[t]: t for t in reversed(range(len(row)))}
        segments, s, f = [], 0, 0
        for t, y in enumerate(row):
            segments.append((s, f))
            if y in data.sent:
                s = t+1
            if y in data.frag:
                f = t+1

        def weight(u):
            return closed.bit_length()-visits[u].bit_length()

        pending = []
        for t in sorted(first.values()):
            y, x = row[t], row[t-1] if t else 0
            if not (visits[x] and visits[y]) or y in previous[x]:
                continue
            j = 10*(event+t)
            peak, r, size, mass, outer, word = log[j:j+6]
            if not size:
                continue
            winner = row_sets[r]
            current = {u for u in winner if weight(u) and first.get(u, t) >= t and u not in previous[x]}
            assert len(current) == size
            i = min((first[u] for u in current & first.keys()), default=None)
            if i is None:
                level = 0
            else:
                level = 1+(segments[t][0] == segments[i][0])+(segments[t][1] == segments[i][1])+(i == t)
            bands[BANDS[level]] += 1
            local = []
            for start in segments[t]:
                units = frozenset(row[start:t])
                overlap = sum(weight(u) for u in winner.intersection(units))
                local.append((mass.bit_length(), len(units).bit_length(), overlap.bit_length()))
            keys = (outer, *local, word)
            keys += (keys,)
            rates = alternative(tables, keys)
            loss = {k: -log2(p) if level == 4 else -log1p(-p)/LN2 for k, p in rates.items()}
            for k in loss:
                scores[k].append(loss[k])
            for k in differences:
                differences[k][level].append(loss[k]-loss["aligned"])
            pending.append((keys, level))
        # Reverse both update loops. Observations in a row share the same
        # pre-row table, and additions to distinct questions commute.
        for keys, level in reversed(pending):
            for h, key in reversed(list(zip(tables, keys, strict=True))):
                h.setdefault(key, [1, 1, 1, 1, 4])[level] += 4
        closed += bool(row)
        row_sets.append(set(row))
        for u in set(row):
            visits[u] += 1
        for x, y in zip([0]+row, row):
            previous[x].add(y)
        event += len(row)+1
    assert event == expected["events"] and dict(bands) == expected["bands"]
    assert dict(zip(NAMES, map(len, tables), strict=True)) == expected["classes"]
    errors = {k: abs(fsum(v)-expected["score"][k]["bits"]) for k, v in scores.items()}
    assert max(errors.values()) < 1e-8
    details = {}
    for name, groups in differences.items():
        change = {k: fsum(g) for k, g in zip(BANDS, groups, strict=True)}
        total = expected["comparisons"]["aligned_vs_"+name]["bits_saved"]
        assert isclose(fsum(change.values()), total, abs_tol=1e-8)
        details[name] = dict(bits_saved_by_aligned=change, on_all_misses=fsum(change[k] for k in BANDS[:-1]))
    return dict(largest_bit_difference=max(errors.values()), attribution=details)


LN2 = log(2)


def exchange_bounds(result):
    counts = {int(k): n for k, n in result["differences"].items()}
    # Exact likelihood ratio against the local tie, then take one log.
    ratio = prod((Fraction(2)/(1+Fraction(2)**(-d)))**n for d, n in counts.items())
    gain = log2(ratio.numerator)-log2(ratio.denominator)
    assert isclose(gain, result["bits_saved_at_one"], abs_tol=1e-10)
    slope = Fraction(sum(d*n for d, n in counts.items()), 2)
    square = sum(d*d*n for d, n in counts.items())
    assert slope == Fraction(result["slope_at_zero"]) and square == result["squared_d"]
    bound = float(slope)-LN2*square/8
    assert bound <= gain
    return dict(lower_bound_bits_at_one=bound, ratio_greater_than_one=ratio > 1)


def main(b, timing, exchange, dest):
    data = Training(b)
    a, e = load(timing), load(exchange)
    here = Path(__file__).resolve().parent
    assert a.pop("inputs") == e.pop("inputs") == data.inputs
    assert a["reader"] == digest(here/"timing.py") and e["reader"] == digest(here/"exchange.py")
    bounds = {name: {key: exchange_bounds(e[name][key]) for key in ("eligible", "unseen_successors")}
              for name in ("row_given_sentence", "sentence_given_fragment")}
    check = verify_timing(data, a)
    save(dest, dict(inputs=data.inputs, timing=a, exchange=e, recount=check, bounds=bounds,
                    reader=digest(Path(__file__)), receipts=dict(timing=digest(timing), exchange=digest(exchange))))
    print(check, bounds, digest(dest))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB recount.py BUILD_ROOT TIMING EXCHANGE NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
