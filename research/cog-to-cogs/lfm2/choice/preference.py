"""Switch circuits for learning and reading a table of whole-answer preferences.

Bits in a Python integer represent independent copies of the same circuit.
Learning uses one copy for the actual sequence, another with exchanged
feedback and one per cyclic shift. No input can change the wiring.
"""
from functools import lru_cache
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'generation'))
from pulse import Circuit, bits, number

LENGTH = 7   # longest recorded candidate: 73 words and punctuation tokens
COUNT = 13   # 7,199 training turns, at most one increment per turn per bank
BANKS = {'global': 1, 'length': 3, 'match': 4, 'joint': 12}
CELLS = sum(BANKS.values())
WIDTH = CELLS * 2 * COUNT


@lru_cache(None)
def address():
    c = Circuit(2 + 2*LENGTH)
    a, b = c.pins[:2]
    left, right = c.pins[2:2+LENGTH], c.pins[2+LENGTH:]
    shorter, longer = c.greater(right, left), c.greater(left, right)
    relative = (c.NOT(c.XOR(shorter, longer)), shorter, longer)
    match = tuple(c.AND(x, y) for y in (c.NOT(b), b) for x in (c.NOT(a), a))
    joint = tuple(c.AND(x, y) for x in match for y in relative)
    c.outputs = (1, *relative, *match, *joint)
    return c


def increment(c, previous, fire):
    result = []
    for old in previous:
        result.append(c.XOR(old, fire))
        fire = c.AND(old, fire)
    return result, fire


@lru_cache(None)
def write():
    # Both rewards first pass through the gating used for the draft request.
    c = Circuit(4 + CELLS + WIDTH)
    a, b, left, right = c.pins[:4]
    take = c.AND(c.AND(a, b), c.XOR(left, right))
    signals = [c.AND(take, y) for y in (left, right)]
    state, overflow = [], []
    for i, active in enumerate(c.pins[4:4+CELLS]):
        for j, signal in enumerate(signals):
            pos = 4 + CELLS + (2*i+j)*COUNT
            new, high = increment(c, c.pins[pos:pos+COUNT], c.AND(active, signal))
            state.extend(new)
            overflow.append(high)
    c.outputs = (*state, *overflow)
    return c


@lru_cache(None)
def freeze():
    c = Circuit(WIDTH)
    c.outputs = tuple(c.greater(c.pins[i+COUNT:i+2*COUNT], c.pins[i:i+COUNT])
                      for i in range(0, WIDTH, 2*COUNT))
    return c


@lru_cache(None)
def select():
    c = Circuit(2*CELLS)
    chosen = []
    first = 0
    for n in BANKS.values():
        # Exactly one address fires within each bank.
        flag = 0
        for i in range(first, first+n):
            flag = c.XOR(flag, c.AND(c.pins[i], c.pins[CELLS+i]))
        chosen.append(flag)
        first += n
    c.outputs = tuple(chosen)
    return c


def inputs(a, b, left, right):
    return a, b, *bits(left, LENGTH), *bits(right, LENGTH)


def fields(flat):
    offset = 0
    banks = {}
    for key, n in BANKS.items():
        banks[key] = list(flat[offset:offset+n])
        offset += n
    assert offset == len(flat)
    return banks


def fit(rows):
    # Row: index, end L/R, reward L/R, request, match L/R, lengths L/R.
    # Nonrequested turns have no draft. Their address cannot affect a write.
    assert len(rows) < 1 << COUNT
    lessons = [r for r in rows if r[5]]
    n = len(lessons)
    assert n
    # Bit 0 is the real experiment. Bits 1..n-1 rotate the feedback by
    # exactly that offset. Bit n exchanges left/right feedback throughout.
    mask = (1 << (n+1)) - 1
    state = (0,)*WIDTH
    ranks = {r[0]: i for i, r in enumerate(lessons)}
    ring = [number(r[s] for r in lessons) for s in (3, 4)]
    for j, e, f, l, r, ask, a, b, u, v in rows:
        assert ask == (e and f and l != r)
        assert (a is None) == (b is None) == (not ask)
        location = address().run(inputs(a or 0, b or 0, u, v))
        if ask:
            i = ranks[j]
            signals = [((x >> i) | (x << (n-i))) & ((1 << n)-1) for x in ring]
            signals[0] |= r << n
            signals[1] |= l << n
        else:
            signals = [l*mask, r*mask]
        assert (signals[0] & 1, signals[1] & 1) == (l, r)
        nxt = write().run((e*mask, f*mask, *signals, *(x*mask for x in location), *state), mask)
        assert not any(nxt[WIDTH:])
        if not ask:
            assert nxt[:WIDTH] == state
        state = nxt[:WIDTH]
    decisions = freeze().run(state, mask)
    counts = fields([[number(p & 1 for p in state[j:j+COUNT]) for j in (i, i+COUNT)]
                     for i in range(0, WIDTH, 2*COUNT)])
    policies = [fields([(d >> k) & 1 for d in decisions]) for k in range(n+1)]
    return dict(counts=counts, learned=policies[0], shifted=policies[1:-1], reversed=policies[-1])


def decide(tables, signals):
    """Cross each frozen table with each observation, in parallel."""
    mask = (1 << len(tables)) - 1
    votes = [number(t[key][i] for t in tables) for key, n in BANKS.items() for i in range(n)]
    choices = []
    for a, b, u, v in signals:
        location = address().run(inputs(a, b, u, v))
        out = select().run((*[z*mask for z in location], *votes), mask)
        choices.append(dict(zip(BANKS, out, strict=True)))
    return choices


def shifted_drafts(table, matrix, sizes):
    # Each bit of matrix[t][0:2] compares draft t to the corresponding
    # pair of candidates. Repack along the other axis for all cyclic shifts.
    assert len(matrix) == len(sizes)
    n = len(sizes)
    mask = (1 << n)-1
    votes = [x*mask for key in BANKS for x in table[key]]
    for j, (u, v) in enumerate(sizes):
        flags = [number((matrix[(j+s) % n][k] >> j) & 1 for s in range(n)) for k in (0, 1)]
        pins = (*flags, *(x*mask for x in (*bits(u, LENGTH), *bits(v, LENGTH))))
        location = address().run(pins, mask)
        yield dict(zip(BANKS, select().run((*location, *votes), mask), strict=True))


def verify():
    # Verify ripple arithmetic at every value, including its overflow bit.
    step = Circuit(COUNT+1)
    updated, high = increment(step, step.pins[:-1], step.pins[-1])
    step.outputs = (*updated, high)
    compare = Circuit(2*COUNT)
    compare.outputs = (compare.greater(compare.pins[COUNT:], compare.pins[:COUNT]),)
    for i in range(1 << COUNT):
        for take in (0, 1):
            x = (*bits(i, COUNT), take)
            y = step.run(x)
            assert number(y) == i+take
            if i in (0, 1, 4095, 8191):
                assert step.literal(x) == y
        for j in (i, i-1, i+1):
            if 0 <= j < 1 << COUNT:
                pins = bits(i, COUNT)+bits(j, COUNT)
                assert compare.run(pins) == (int(j > i),)
                if i in (0, 4095, 8191):
                    assert compare.literal(pins) == compare.run(pins)
    for i in range(4):
        for u, v in [(3, 3), (31, 32), (73, 2)]:
            x = inputs(*bits(i, 2), u, v)
            a = address().run(x)
            assert a == address().literal(x)
            index = int(u < v) + 2*int(v < u)
            assert [z.index(1) for z in fields(a).values()] == [0, index, i, 3*i+index]
            assert sum(a) == 4
            for k in (0, 1):
                y = (*a, *(b ^ k for b in a))
                assert select().literal(y) == select().run(y) == (1-k,)*4
    return {k: c.size() for k, c in [('location', address()), ('increment', step), ('compare', compare),
                                    ('write', write()), ('freeze', freeze()), ('select', select())]}


if __name__ == '__main__':
    assert __debug__
    print(verify())
