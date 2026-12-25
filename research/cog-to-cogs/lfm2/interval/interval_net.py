"""One vote bank over growing intersections of draft and passage positions.

One bit per MEM position for intersections; one low bit per byte for
independent interval scores or updates. The scalar path is a replay only.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'generation'))
from pulse import Circuit, bits, number, ones

WIDTH = 32
TRANSPOSE = tuple(bytes((x >> b) & 1 for x in range(256)) for b in range(8))


def pack(values):
    """Transpose signed 32-bit words to the byte-spaced lanes of pulse.py."""
    data = struct.pack(f'<{len(values)}i', *values)
    return tuple(int.from_bytes(data[j::4].translate(table), 'little')
                 for j in range(4) for table in TRANSPOSE)


def unpack(word, n):
    rows = zip(*(x.to_bytes(n, 'little') for x in word), strict=True)
    return [number(v[:-1]) - (v[-1] << (WIDTH-1)) for v in rows]


@lru_cache(None)
def intersect():
    c = Circuit(4)
    extended, hits, left, right = c.pins
    live = c.AND(extended, hits)
    free = c.AND(live, c.AND(c.NOT(left), c.NOT(right)))
    c.outputs = (live, c.AND(live, left), c.AND(live, right), free)
    return c


def intervals(doc, draft):
    """Yield start, exclusive end, extends left/right, maximal somewhere."""
    posting = defaultdict(int)
    for j, w in enumerate(doc):
        posting[w] |= 1 << j
    mask = (1 << len(doc))-1
    step = intersect()
    for a in range(len(draft)):
        live = mask
        prev = posting[draft[a-1]] if a else 0
        for b in range(a+1, len(draft)+1):
            # j is the final matched position in MEM. Its neighbors for
            # this length are j-(b-a) and j+1. Test each occurrence.
            left = (prev << (b-a)) & mask
            right = (posting[draft[b]] >> 1) if b < len(draft) else 0
            shift = mask if b == a+1 else (live << 1) & mask
            live, l, r, full = step.run((shift, posting[draft[b-1]], left, right), mask)
            if not live:
                break
            yield a, b, bool(l), bool(r), bool(full)


def literal(doc, draft):
    """Scalar comparison at each pair of literal starting positions."""
    flags = defaultdict(lambda: [False, False, False])
    for i, word in enumerate(draft):
        for j, other in enumerate(doc):
            if other != word:
                continue
            left = i > 0 and j > 0 and draft[i-1] == doc[j-1]
            k = 1
            while True:
                right = i+k < len(draft) and j+k < len(doc) and draft[i+k] == doc[j+k]
                f = flags[i, i+k]
                f[0] |= left
                f[1] |= right
                f[2] |= not left and not right
                if not right:
                    break
                k += 1
    return [(i, j, *flags[i, j]) for i, j in sorted(flags)]


@lru_cache(None)
def adder():
    c = Circuit(2*WIDTH)
    c.outputs = c.add(c.pins[:WIDTH], c.pins[WIDTH:])
    return c


@lru_cache(None)
def contest(index_bits):
    # Compare signed sums, retaining the left entry on ties or byes.
    size = WIDTH+index_bits
    c = Circuit(2*size+1)
    a, b = c.pins[:size], c.pins[size:2*size]
    sign = WIDTH-1
    k = c.greater((*b[:sign], c.NOT(b[sign])), (*a[:sign], c.NOT(a[sign])))
    c.outputs = c.select(c.AND(k, c.pins[-1]), b, a)
    return c


def winner(word, n):
    assert n > 0
    w = max(1, (n-1).bit_length())
    assert w < WIDTH
    state = (*word, *pack(range(n))[:w])
    high = ones(n)
    step = 1
    while step < n:
        other = [v >> (8*step) for v in state]
        state = contest(w).run((*state, *other, high >> (8*step)), high)
        step <<= 1
    return number(v & 1 for v in state[WIDTH:])


@lru_cache(None)
def update():
    # Each lane is one addressed feature. Equal target and prediction
    # features cancel. Every other lane receives one signed pulse.
    c = Circuit(5 + 3*WIDTH)
    seen, correct, on_target, on_prediction, reverse = c.pins[:5]
    fire = c.AND(c.AND(seen, c.NOT(correct)), c.XOR(on_target, on_prediction))
    negative = c.XOR(on_prediction, reverse)
    live, total, remaining = [c.pins[5+k*WIDTH:5+(k+1)*WIDTH] for k in range(3)]
    one = (1,)+(0,)*(WIDTH-1)
    neg_remaining = c.add(tuple(c.NOT(x) for x in remaining), one)
    delta = c.select(negative, (1,)*WIDTH, one)
    mass = c.select(negative, neg_remaining, remaining)
    c.outputs = (*c.select(fire, c.add(live, delta), live),
                 *c.select(fire, c.add(total, mass), total), fire)
    return c


@lru_cache(None)
def route():
    c = Circuit(4)
    left, right, present, prior = c.pins
    use = c.AND(present, c.AND(c.NOT(left), c.NOT(right)))
    c.outputs = (c.choose(use, 0, prior), use)
    return c


def shape(w):
    if w is None:
        return 0
    return int(any(c.isalpha() for c in w)) | (int(any(c.isdigit() for c in w)) << 1) | (
        int(any(not c.isalnum() for c in w)) << 2)


def features(question, draft, spans):
    """Each column has its own addresses; no reference, source name or reader."""
    q, t = question[0], question[1] if len(question) > 1 else None
    keys = set(question)
    kinds = {w: shape(w) for w in (*draft, None)}
    for a, b, left, right, full in spans:
        first, last = draft[a], draft[b-1]
        before = draft[a-1] if a else None
        after = draft[b] if b < len(draft) else None
        extent = (left, right, full)
        start, end = a.bit_length(), (len(draft)-b).bit_length()
        length = (b-a).bit_length()
        flank = (kinds[before], kinds[after])
        inside = (kinds[first], kinds[last])
        seq = draft[a:b]
        overlap = sum(w in keys for w in seq)
        repeated = (overlap.bit_length(), (len(seq)-overlap).bit_length())
        flags = (before in keys, first in keys, last in keys, after in keys)
        types = (sum(kinds[w] == 4 for w in seq).bit_length(), any(kinds[w] & 2 for w in seq))
        yield (first, last, before, after, (before, first), (last, after), inside, flank,
               (inside, flank), extent, (extent, length), (before, after),
               start, end, length, (start, length), (end, length),
               flags, repeated, types, (flags, extent), (flags, length), (types, length),
               (repeated, extent), (repeated, types), (repeated, length), (kinds[first], flags),
               (q, first), (q, last), (q, before), (q, after), (q, length), (q, start), (q, end),
               (q, inside), (q, flank), (q, flags), (q, repeated), (q, extent), (q, types),
               (t, before), (t, first), (t, length), (t, inside), (t, repeated), (t, extent),
               (kinds[first], before), (kinds[last], after), (extent, types), (flags, types))


def score(columns, weights):
    """One lane per complete interval, one signed adder per feature column."""
    words = (0,)*WIDTH
    n = len(columns[0])
    mask = ones(n)
    for i, values in enumerate(columns):
        pins = [weights.get((i, value), 0) for value in values]
        if any(pins):
            words = adder().run((*words, *pack(pins)), mask)
    return words


class Pool:
    def __init__(self, doc, question, draft, maximal=False):
        self.draft = draft
        self.spans = list(intervals(doc, draft))
        assert self.spans == literal(doc, draft)
        if maximal:
            self.spans = [s for s in self.spans if s[-1]]
        self.fields = list(features(question, draft, self.spans))
        self.columns = list(zip(*self.fields, strict=True))
        self.n = len(self.spans)

    def words(self, i):
        a, b, *_ = self.spans[i]
        return self.draft[a:b]

    def choose(self, weights, reference):
        value = score(self.columns, weights)
        expected = [sum(reference.get(k, 0) for k in enumerate(row)) for row in self.fields]
        assert value == pack(expected)
        index = winner(value, self.n)
        assert index == max(range(self.n), key=expected.__getitem__)
        return index


class Bank:
    def __init__(self, n, reverse=False):
        self.reverse = reverse
        self.live, self.total = {}, {}
        self.scalar, self.snapshots = Counter(), Counter()
        self.n = n
        self.trace = []

    def step(self, pool, reveal):
        remaining = self.n - len(self.trace)
        assert remaining > 0 and pool.n
        # Each feature can move by at most one per lesson. Even the
        # largest possible sum of snapshots must fit a signed score.
        assert len(pool.columns)*self.n*(self.n+1)//2 < 1 << (WIDTH-1)
        chosen = pool.choose(self.live, self.scalar)
        target = reveal()
        hits = [int(pool.words(i) == target) for i in range(pool.n)]
        best = winner(pack(hits), pool.n)
        assert best == (hits.index(1) if any(hits) else 0)
        positive = dict(enumerate(pool.fields[best]))
        negative = dict(enumerate(pool.fields[chosen]))
        keys = list(dict.fromkeys([*positive.items(), *negative.items()]))
        count = len(keys)
        mask = ones(count)
        fired = update().run((hits[best]*mask, hits[chosen]*mask,
                              pack([positive[i] == x for i, x in keys])[0],
                              pack([negative[i] == x for i, x in keys])[0],
                              int(self.reverse)*mask,
                              *pack([self.live.get(k, 0) for k in keys]),
                              *pack([self.total.get(k, 0) for k in keys]),
                              *(v*mask for v in bits(remaining, WIDTH))), mask)
        live = unpack(fired[:WIDTH], count)
        total = unpack(fired[WIDTH:-1], count)
        for i, k in enumerate(keys):
            if (fired[-1] >> (8*i)) & 1:
                self.live[k], self.total[k] = live[i], total[i]
        if any(hits) and not hits[chosen]:
            plus, minus = positive.items(), negative.items()
            if self.reverse:
                plus, minus = minus, plus
            self.scalar.update(plus)
            self.scalar.subtract(minus)
        # Count every snapshot in the reference, including no-op lessons.
        self.snapshots.update(self.scalar)
        # Pulses already include their contribution to future snapshots.
        assert all(self.live.get(k, 0) == self.scalar[k] and
                   self.total.get(k, 0) == self.snapshots[k]+(remaining-1)*self.scalar[k] for k in keys)
        self.trace.append([pool.n, chosen, best if hits[best] else None, hits[chosen], fired[-1].bit_count()])

    def freeze(self):
        assert len(self.trace) == self.n
        assert self.scalar == Counter(self.live) and self.snapshots == Counter(self.total)
        return self.total, self.snapshots
