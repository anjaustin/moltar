"""Supplemental replay of the primary panel through the scheduled site pulses.

One bit per teacher, all 585 lanes at once. No gate evaluation or table lookup
in the learner. The only allowed boards in these programs are horizontal
pairs and isolated sites. Activity leaving a board disappears.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if not __debug__ or not sys.flags.isolated or not sys.flags.no_site:
    sys.exit("Use python3 -IBS wires.py")
for name, digest in json.loads((HERE/"lock.json").read_bytes())["inputs"].items():
    assert sha256((HERE.parents[2]/name).read_bytes()).hexdigest() == digest
import predict as p


def sites(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length()-1
        bits -= low


@lru_cache(None)
def schedule(program):
    program.check()
    assert all(b.height == 1 and b.width in (1, 2) for b in program.boards)
    left = {i for i, b in program.starts() if b.width == 2}
    routes = [[] for _ in program.base]
    for t, i, u, j in program.links:
        routes[t].append((i, u, j))
    return left, routes, [tuple(sites(word)) for word in program.base]


def clock(program, old, high, labels=None):
    left, routes, fixed = schedule(program)
    field = old.copy()
    events = [dict.fromkeys(ports, high) for ports in fixed]
    if labels:
        for i, mask in enumerate(labels, p.N+2):
            assert i not in events[0]
            events[0][i] = mask
    for t, active in enumerate(events):
        for i, pulse in active.items():
            if i in left:
                east = field[i] & pulse
                if east:
                    assert i+1 not in events[t+1]
                    events[t+1][i+1] = east
            field[i] ^= pulse
        for i, u, j in routes[t]:
            assert j not in events[u]
            events[u][j] = active.get(i, 0)
    return field, events


def train(high, labels, fits):
    c = p.learner()
    layout, taps = c.layout()
    base = [word << p.N for word in layout.base] + [0, 0]
    wires = [p.Wire(t, i+p.N, u, j+p.N) for t, i, u, j in layout.links]
    for j, pin in enumerate(c.outputs[:32]):
        t, i = taps[pin]
        wires.append(p.Wire(t, i+p.N, len(base)-2, p.TABLE+2*j))
    program = p.Program(p.BOARDS+layout.boards, tuple(base), tuple(wires))
    field, events = clock(program, [0]*sum(b.size for b in program.boards), high, labels)
    for j, pin in enumerate(c.outputs):
        want = sum(1 << k for k, fit in enumerate(fits) if fit & (1 << j))
        t, i = taps[pin]
        assert events[t].get(i+p.N, 0) == want
        if j < 32:
            assert field[p.TABLE+2*j] == want
    return field[:p.N]


def replay():
    raw = (HERE/"results.json").read_bytes()
    assert sha256(raw).hexdigest() == "9c2803d18bac7a3b57aece08cb5795f3dc5125724b1a074619d699cf6f8ce99c"
    result = json.loads(raw)
    records = result["records"]
    keys = [bytes.fromhex(k) for k in records]
    high = (1 << len(keys))-1
    truth = {(): 0}
    words = [list(product(range(4), repeat=n)) for n in range(1, 8)]
    for group in words:
        for w in group:
            out = 0
            for k, teacher in enumerate(keys):
                s = 0
                for x in w:
                    s = teacher[5*s+1+x]
                out |= teacher[5*s] << k
            truth[w] = out
    initial = train(high, [truth[w] for w in p.WORDS], [x[0] for x in records.values()])
    assert not (initial[0] | initial[2])
    checks = Counter()
    fields, visible, hidden, flipped = {(): initial}, {}, {}, {}
    for group in words:
        for w in group:
            start = fields[w[:-1]]
            f, events = clock(p.frame(w[-1]), start, high)
            assert f[0] == events[29].get(1, 0) == truth[w]
            assert f[2] == events[29].get(3, 0)
            assert initial[4:p.CMD:2] == f[4:p.CMD:2]
            checks["normal_frames"] += len(keys)
            visible[w], hidden[w] = f[0], f[2]
            if len(w) < 7:
                fields[w] = f
            else:
                swapped, events = clock(p.frame(w[-1], flip=True), start, high)
                assert initial[4:p.CMD:2] == swapped[4:p.CMD:2]
                flipped[w] = events[29].get(1, 0)
                assert swapped[0] == flipped[w]
                checks["flip_frames"] += len(keys)
    for lead, (a, b), tail in product(range(4), combinations(range(4), 2), words[3]):
        h, k = (lead, a)+tail, (lead, b)+tail
        eligible = high
        for n in range(1, 7):
            eligible &= ~(truth[h[:n]] ^ truth[k[:n]])
        changed = eligible & (hidden[h] ^ hidden[k])
        for x in range(4):
            u, v = h+(x,), k+(x,)
            distinct = truth[u] ^ truth[v]
            assert not (eligible & distinct & ~changed)
            # In these lanes the other run's hidden bit is exactly the complement.
            assert not (changed & ((flipped[u] ^ visible[v]) | (flipped[v] ^ visible[u])))
            checks["exchanged_different"] += bin(changed & distinct).count("1")
            checks["exchanged_same"] += bin(changed & ~distinct).count("1")
    assert checks["exchanged_different"] == result["primary"]["totals"]["diverge"]
    assert checks["exchanged_same"] == result["primary"]["swap"]["different_bits_agree"]
    return dict(teachers=len(keys), training_outputs_checked=40*len(keys), **checks)


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2))
