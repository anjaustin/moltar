"""Finite checks independent of the recordings. Run with python -IBS."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interval_net as net


def scan():
    cases = [s for n in range(7) for s in product('ab', repeat=n)]
    for a in cases:
        for b in cases:
            intervals = list(net.intervals(a, b))
            assert intervals == net.literal(a, b)
            assert {b[i:j] for i, j, *_ in intervals} == {
                b[i:j] for i in range(len(b)) for j in range(i+1, len(b)+1)
                if any(a[t:t+j-i] == b[i:j] for t in range(len(a)))}
    return len(cases)**2


def cells():
    for x in product(range(2), repeat=4):
        l, r, present, prior = x
        for c in net.route(), net.intersect():
            assert c.literal(x) == c.run(x)
        assert net.number(net.route().run(x)) == (2 if present and not (l or r) else prior)
    cases = 0
    for value, total, n in [(-5, -33, 745), (0, 0, 1), (2, 20_000, 144)]:
        for x in product(range(2), repeat=5):
            seen, correct, a, b, reverse = x
            inputs = (*x, *[v for j in (value, total, n) for v in net.pack([j])])
            y = net.update().run(inputs)
            delta = (a-b)*(1-2*reverse)*seen*(1-correct)
            assert net.unpack(y[:net.WIDTH], 1) == [value+delta]
            assert net.unpack(y[net.WIDTH:-1], 1) == [total+n*delta]
            assert y[-1] == int(delta != 0)
            if x in ((1, 0, 1, 0, 0), (1, 0, 1, 0, 1)):
                assert y == net.update().literal(inputs)
            cases += 1
    return cases


def tournament():
    cases = 0
    for n in range(1, 9):
        for scores in product((-(1 << 31), 0, (1 << 31)-1), repeat=n):
            packed = net.pack(scores)
            assert net.unpack(packed, n) == list(scores)
            assert net.winner(packed, n) == scores.index(max(scores))
            cases += 1
    for n in (31, 32, 33, 255, 256, 257, 7381):
        for k in (0, n//2, n-1):
            assert net.winner(net.pack([17 if i == k else -1 for i in range(n)]), n) == k
            cases += 1
    for a, b in product((-7, 0, 12), repeat=2):
        x = (*net.pack([a]), 0, *net.pack([b]), 1, 1)
        c = net.contest(1)
        assert c.run(x) == c.literal(x) == (*net.pack([max(a, b)]), int(b > a))
        pins = (*net.pack([a]), *net.pack([b]))
        assert net.adder().run(pins) == net.adder().literal(pins) == net.pack([a+b])
    return cases


if __name__ == '__main__':
    assert __debug__
    print('Passage/draft pairs:', scan())
    print('Write conditions and states:', cells())
    print('Signed tournaments:', tournament())
