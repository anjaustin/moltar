"""Outcome-driven state allocation. Integers pack independent binary lanes."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"research/cog-to-cogs/generation"))
from pulse import Circuit, number


def comparison(c, pins):
    left, right, prior, a, b, d, e, incoming = pins
    # A disagreement already established at any suffix persists.
    equal = c.NOT(c.XOR(left, right))
    for term in (prior, a, b, d, e):
        equal = c.AND(equal, c.NOT(term))
    different = c.NOT(equal)
    onward = c.AND(incoming, different)
    return different, onward, c.XOR(incoming, onward)


def half_add(c, pins):
    return c.XOR(*pins), c.AND(*pins)


@lru_cache(None)
def cell(kind):
    n, logic = {"compare": (8, comparison), "tally": (2, half_add)}[kind]
    c = Circuit(n)
    c.outputs = logic(c, c.pins)
    return c


def layer(arity, previous, fresh, high, compare, add, mode="clean"):
    """Wiring depends only on alphabet, presentation size and the fixed cut.

    For literal compilation the inputs are pin IDs. For batched execution they
    are bit planes. No comparison result selects an operation in this program.
    """
    old_y, old_diff = previous
    start = len(old_y)
    y = old_y + fresh
    n = len(y)
    assert arity in (2, 4) and n == arity*start+1
    assert mode in ("clean", "cut", "one_cut")
    diff, rows = [None]*n, [None]*n
    count = [0]*n.bit_length()
    for i in reversed(range(n)):
        di, row, remaining = [], [], high
        for j in range(i):
            if i >= start:
                a, b, prior = y[i], y[j], 0
                children = (0, 0, 0, 0)
            else:
                a, b, prior = 0, 0, old_diff[i][j]
                children = [0]*4
                if mode != "cut":
                    for x in range(arity):
                        # Binary heap indices for 0^7 and 0^6: 127, 63.
                        if mode == "one_cut" and (i, j, x) == (127, 63, 0):
                            continue
                        children[x] = diff[arity*i+1+x][arity*j+1+x]
            signal, remaining, take = compare((a, b, prior, *children, remaining))
            di.append(signal)
            row.append(take)
        diff[i] = di
        row.append(remaining)  # one unclaimed pulse activates this row's own state
        rows[i] = row
        carry = remaining
        for k in range(len(count)):
            count[k], carry = add((count[k], carry))
    return (y, diff), rows, count


def stream(arity, inputs, depth, high, mode="clean"):
    """Only the next complete layer of outcomes enters at each clock boundary."""
    previous = ([0], [[]])
    cmp, tally = cell("compare"), cell("tally")
    def compare(pins):
        return cmp.run(pins, high)
    def add(pins):
        return tally.run(pins, high)
    yield 0, previous, [[high]], [high]
    for level in range(1, depth+1):
        fresh = list(next(inputs))
        previous, rows, count = layer(arity, previous, fresh, high, compare, add, mode)
        yield level, previous, rows, count


def drive(c, arity, y, rows, active, command):
    """One active state and one action address exactly one row. Leaf -> reset."""
    n = len(y)
    nxt = [0]*n
    for i, flag in enumerate(active):
        for x in range(arity):
            pulse = c.AND(flag, command[x])
            addr = arity*i+1+x
            if addr >= n:
                nxt[0] = c.XOR(nxt[0], pulse)
            else:
                for j, wire in enumerate(rows[addr]):
                    nxt[j] = c.XOR(nxt[j], c.AND(pulse, wire))
    out = 0
    for flag, label in zip(nxt, y):
        out = c.XOR(out, c.AND(flag, label))
    return nxt, out


def connected():
    c = Circuit(10)  # six labels followed by four test symbols
    previous = ([0], [[]])
    out = []
    for fresh in (c.pins[:2], c.pins[2:6]):
        previous, rows, count = layer(2, previous, list(fresh), 1,
                                      lambda v: comparison(c, v), lambda v: half_add(c, v))
        out.extend(count)
        out.extend(w for row in rows for w in row)
    current = [1]+[0]*6
    for x in c.pins[6:]:
        current, answer = drive(c, 2, previous[0], rows, current, (c.NOT(x), x))
        out.extend([*current, answer])
    c.outputs = tuple(out)
    return c


def certify():
    costs = {}
    for kind in ("compare", "tally"):
        c = cell(kind)
        for pins in product((0, 1), repeat=c.inputs):
            actual = c.literal(pins)
            if kind == "compare":
                different = int(pins[0] != pins[1] or any(pins[2:7]))
                assert actual == (different, pins[-1]*different, pins[-1]*(1-different))
            else:
                assert number(actual) == sum(pins)
        costs[kind] = dict(**c.size(), literal_inputs=1 << c.inputs)
    c = connected()
    for labels in product((0, 1), repeat=6):
        test = labels[:4]
        literal = c.literal(labels+test)
        expected = []
        for d, (y, _), rows, count in stream(2, iter([labels[:2], labels[2:]]), 2, 1):
            if d:
                expected.extend(count)
                expected.extend(v for row in rows for v in row)
        state = 0
        for x in test:
            addr = 2*state+1+x
            state = rows[addr].index(1) if addr < len(rows) else 0
            expected.extend([int(s == state) for s in range(7)]+[y[state]])
        assert literal == tuple(expected)
    return dict(**costs, connected=dict(**c.size(), literal_inputs=64))
