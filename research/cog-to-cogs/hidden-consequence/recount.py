"""Supplemental arithmetic check, after the lock. Uses no experiment imports.

This oracle sees teacher states. It never supplies an input to the learner.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PORTS = range(4)


def machines():
    # Name minimal states in first-visit order, with no state partition routine.
    yield (0,), ((0,)*4,)
    for edges in product(range(2), repeat=8):
        if 1 in edges[:4]:
            yield (0, 1), (edges[:4], edges[4:])
    for edges in product(range(3), repeat=12):
        if 1 not in edges[:4] or 2 not in edges[:8] or edges.index(2) < edges.index(1):
            continue
        rows = edges[:4], edges[4:8], edges[8:]
        for colors, a, b in (((0, 0, 1), 0, 1), ((0, 1, 0), 0, 2), ((0, 1, 1), 1, 2)):
            if any(colors[i] != colors[j] for i, j in zip(rows[a], rows[b])):
                yield colors, rows


def expected(colors, rows):
    # Derive expected codes from the *actual* reachable rows for this audit.
    code, signal = list(colors), 0
    for a, b in combinations(range(len(rows)), 2):
        if colors[a] == colors[b]:
            x = next(x for x in PORTS if colors[rows[a][x]] != colors[rows[b][x]])
            signal |= 1 << (4*colors[a]+x)
            one = b if a == 0 or colors[rows[b][x]] else a
            code[one] += 2
    table = sum(code[t] << (8*code[i]+2*x) for i, row in enumerate(rows)
                for x, t in enumerate(row))
    return table + (signal << 32)


def count_pairs(colors, rows):
    # Count prefixes by their pair of *teacher* states. Extend with all common
    # actions, dropping a pair immediately if any past response disagrees.
    pairs = Counter()
    for s in rows[0]:
        for a, b in combinations(rows[s], 2):
            if colors[a] == colors[b]:
                pairs[a, b] += 1
    for _ in range(4):
        new = Counter()
        for (s, t), n in pairs.items():
            for a, b in zip(rows[s], rows[t]):
                if colors[a] == colors[b]:
                    new[a, b] += n
        pairs = new
    different = preserved = 0
    for (s, t), n in pairs.items():
        if s != t:
            d = sum(colors[a] != colors[b] for a, b in zip(rows[s], rows[t]))
            different += d*n
            preserved += (4-d)*n
    return sum(pairs.values()), different, preserved


def check():
    result = (HERE/"results.json").read_bytes()
    assert result == (HERE/"replay-39.json").read_bytes()
    d = json.loads(result)
    assert d["lock_sha256"] == sha256((HERE/"lock.json").read_bytes()).hexdigest()
    for k, v in json.loads((HERE/"lock.json").read_bytes())["inputs"].items():
        assert sha256((HERE.parents[2]/k).read_bytes()).hexdigest() == v
    records, by_size, panel, totals = [], Counter(), set(), Counter()
    for colors, rows in machines():
        n = len(colors)
        by_size[str(n)] += 1
        key = bytes(x for q, row in zip(colors, rows) for x in (q, *row))
        value = expected(colors, rows)
        records.append((key, value))
        initial = tuple(colors[s] for s in rows[0])
        if initial != (0, 1, 0, 0):
            continue
        if any(tuple(colors[t] for t in rows[s]) != (0, 1, y, y)
               for s, y in zip(rows[0], initial)):
            continue
        panel.add(key.hex())
        assert value == d["records"][key.hex()][0]
        matched, divergent, same = count_pairs(colors, rows)
        totals["matched_histories"] += matched
        totals["diverge"] += divergent
        totals["agree"] += 4*matched-divergent
        totals["behaviors_with_divergence"] += bool(divergent)
        totals["different_bits_agree"] += same
        original = [0]*8
        for length in range(1, 5):
            for w in product(PORTS, repeat=length):
                target = current = 0
                for x in w:
                    target = rows[target][x]
                    slot = 4*current+x
                    current = original[slot]
                original[slot] = colors[target]
        assert sum(x << (2*i) for i, x in enumerate(original)) == d["records"][key.hex()][1]
    assert panel == set(d["records"])
    assert by_size == d["wide"]["by_minimal_states"] == d["wide"]["exact_by_states"]
    checksum = sha256()
    for key, value in sorted(records):
        checksum.update(bytes([len(key)//5])+key+value.to_bytes(5, "little"))
    assert checksum.hexdigest() == d["wide"]["fit_sha256"]
    scores = d["primary"]
    for k, v in totals.items():
        assert v == (scores["swap"] if k == "different_bits_agree" else scores["totals"])[k]
    assert totals["diverge"] == scores["swap"]["both_transferred"]
    assert scores["swap"]["changed_on_agreement"] == 0
    assert d["outside"]["prediction"] == [1, 1] and d["outside"]["truth"] == [1, 0]
    return dict(result_sha256=sha256(result).hexdigest(), records_sha256=checksum.hexdigest(),
                by_size=by_size, primary=len(panel), pairs=totals)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions must be enabled")
    print(json.dumps(check(), sort_keys=True, indent=2))
