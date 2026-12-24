"""Supplemental audit from teacher-state partitions, with no experiment imports.

Uses privileged teacher state only after the recorded predictions. Independently
names minimal teachers in BFS order and reconstructs every routing digest.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import struct
import sys

HERE = Path(__file__).resolve().parent


def partition(colors, edges):
    ids, new = {}, []
    for v, row in zip(colors, edges):
        fingerprint = (v, *(colors[t] for t in row))
        new.append(ids.setdefault(fingerprint, len(ids)))
    return new


def encode(colors, edges):
    return bytes(t for v, row in zip(colors, edges) for t in (v, *row))


def minimal_binary():
    for n in range(1, 5):
        for moves in product(range(n), repeat=2*n):
            # Require every new state to be reached from an earlier one,
            # with state numbers increasing in order of first observation.
            found = 0
            for i, t in enumerate(moves):
                if i//2 > found or t > found+1:
                    break
                found = max(found, t)
            else:
                if found != n-1:
                    continue
                edges = [moves[i:i+2] for i in range(0, 2*n, 2)]
                for rest in product((0, 1), repeat=n-1):
                    colors = (0,)+rest
                    groups = colors
                    for _ in range(n-1):
                        groups = partition(groups, edges)
                    if len(set(groups)) == n:
                        yield encode(colors, edges)


def canonical(colors, edges):
    classes = colors
    while True:
        finer = partition(classes, edges)
        if finer == classes:
            break
        classes = finer
    order, replies, moves = [0], [], []
    for g in order:
        i = classes.index(g)
        replies.append(colors[i])
        row = []
        for t in edges[i]:
            if classes[t] not in order:
                order.append(classes[t])
            row.append(order.index(classes[t]))
        moves.append(row)
    return encode(replies, moves)


def route_series(key, a, depth, cut):
    colors = list(key[::a+1])
    edges = [key[j+1:j+a+1] for j in range(0, len(key), a+1)]
    # For each suffix length group teacher states by all answers through
    # that length. Look up the first prefix reaching each such class.
    layers = [[0]]
    for _ in range(depth):
        layers.append([t for s in layers[-1] for t in edges[s]])
    states = [s for layer in layers for s in layer]
    first = {}
    for j, s in enumerate(states):
        first.setdefault(s, j)
    groups = colors
    earliest = []
    for _ in range(depth+1):
        indices = {}
        for s, j in first.items():
            indices.setdefault(groups[s], j)
        earliest.append([indices.get(g) for g in groups])
        if not cut:
            groups = partition(groups, edges)
    for h in range(depth+1):
        route = [earliest[h-d][s] for d, layer in enumerate(layers[:h+1]) for s in layer]
        slots = sorted(set(route))
        renamed = {u: i for i, u in enumerate(slots)}
        y = [colors[states[u]] for u in slots]
        moves = [tuple(renamed[route[z]] if z < len(route) else 0
                       for z in range(u*a+1, u*a+a+1)) for u in slots]
        yield route, len(slots), canonical(y, moves) == key, y, moves, colors, edges


def audit(panel, keys):
    depth = panel["depth"]
    n = depth+1
    a = panel["arity"]
    ledgers = [sha256() for _ in range(n)]
    counts = [Counter() for _ in range(n)]
    exact = [0]*n
    correct_size = [0]*n
    incorrect_stop = heldout_errors = 0
    for key in keys:
        previous = 0
        stopped = False
        for d, (route, size, ok, y, moves, colors, edges) in enumerate(
                route_series(key, a, depth, panel["mode"] == "cut")):
            ledgers[d].update(bytes([len(key)])+key+struct.pack("<%dH" % len(route), *route))
            counts[d][str(size)] += 1
            exact[d] += ok
            correct_size[d] += size == len(colors)
            if previous == size and not stopped:
                incorrect_stop += not ok
                stopped = True
            previous = size
        if not ok:
            # Counts with multiplicity at exactly depth+1, no terminal labels.
            paths = {(0, 0): 1}
            for _ in range(n):
                following = Counter()
                for (s, t), weight in paths.items():
                    for pair in zip(edges[s], moves[t]):
                        following[pair] += weight
                paths = following
            heldout_errors += sum(v for (s, t), v in paths.items() if colors[s] != y[t])
    assert [h.hexdigest() for h in ledgers] == panel["route_sha256"]
    assert counts == panel["counts"]
    assert exact == [s["exact"] for s in panel["scores"]]
    assert correct_size == [s["correct_size"] for s in panel["scores"]]
    assert incorrect_stop == panel["first_plateau"]["wrong"]
    assert heldout_errors == panel["scores"][-1]["heldout_errors"]
    return dict(tasks=len(keys), layers_checked=n, exact=exact,
                wrong_at_first_plateau=incorrect_stop, heldout_errors=heldout_errors)


def main():
    raw = (HERE/"results.json").read_bytes()
    assert raw == (HERE/"replay-39.json").read_bytes()
    d = json.loads(raw)
    assert d["lock_sha256"] == sha256((HERE/"lock.json").read_bytes()).hexdigest()
    for path, expected in json.loads((HERE/"lock.json").read_bytes())["inputs"].items():
        assert sha256((HERE.parents[2]/path).read_bytes()).hexdigest() == expected
    census = sorted(minimal_binary())
    old = json.loads((HERE.parent/"hidden-consequence/results.json").read_bytes())
    earlier = [bytes.fromhex(k) for k in sorted(old["records"])]
    periodic = []
    for x, n in product(range(4), (3, 4)):
        moves = [[(s+int(x == j)) % n for j in range(4)] for s in range(n)]
        periodic.append(encode([int(s == 2) for s in range(n)], moves))
    extended = [bytes([0, 0, 0])]
    for n in range(1, 12):
        extended.append(encode([0]*n+[1], list(zip([*range(1, n+1), n], range(n+1)))))
    for n in (2, 4, 8, 16, 32, 64):
        extended.append(encode([int(i >= n//2) for i in range(n)],
                               [[(i*2+x) & (n-1) for x in range(2)] for i in range(n)]))
    panels = dict(census=census, cut=census, periodic=periodic, historical=earlier, extended=extended)
    return dict(results_sha256=sha256(raw).hexdigest(),
                panels={name: audit(d[name], keys) for name, keys in panels.items()})


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled")
    print(json.dumps(main(), sort_keys=True, indent=2))
