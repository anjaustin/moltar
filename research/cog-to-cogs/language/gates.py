"""Reusable switch circuits. One bit of an integer per parallel wire."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"generation"))
from pulse import Circuit, bits, number


WIDTH = 17  # 256 x 256 distinct pairs; also bounds each actual record count.
NAMES = dict(inc=WIDTH, greater=WIDTH*2, split=WIDTH*3, eq=16,
             join=2, meet=2, except_=2, observe=3, union=3, eligible=3,
             scan=2, reply=3, select=5, collide=2)


def either(c, x, y):
    return c.XOR(c.XOR(x, y), c.AND(x, y))


@lru_cache(None)
def cell(name):
    c = Circuit(NAMES[name])
    p = c.pins
    if name == "inc":
        out, carry = [], 1
        for x in p:
            out.append(c.XOR(x, carry))
            carry = c.AND(x, carry)
        c.outputs = (*out, carry)
    elif name == "greater":
        c.outputs = (c.greater(p[:WIDTH], p[WIDTH:]),)
    elif name == "split":
        # A pair arrives only at an occupied address. Widen before doubling.
        twice = (0,) + p[:WIDTH]
        a = c.greater(twice, p[WIDTH:2*WIDTH]+(0,))
        b = c.greater(twice, p[2*WIDTH:]+(0,))
        c.outputs = (c.AND(c.NOT(a), c.NOT(b)),)
    elif name == "eq":
        flag = 1
        for a, b in zip(p[:8], p[8:]):
            flag = c.AND(flag, c.NOT(c.XOR(a, b)))
        c.outputs = (flag,)
    elif name == "join":
        c.outputs = (either(c, *p),)
    elif name == "meet":
        c.outputs = (c.AND(*p),)
    elif name == "except_":
        c.outputs = (c.AND(p[0], c.NOT(p[1])),)
    elif name == "observe":
        once, twice, event = p
        c.outputs = either(c, once, event), either(c, twice, c.AND(once, event))
    elif name == "union":
        # The second register records support for two distinct alternatives.
        seen, ambiguous, incoming = p
        c.outputs = either(c, seen, incoming), either(c, ambiguous, c.AND(seen, incoming))
    elif name == "eligible":
        supported, ambiguous, blocked = p
        c.outputs = (c.AND(supported, c.NOT(either(c, ambiguous, blocked))),)
    elif name == "scan":
        known, positive = p
        c.outputs = c.NOT(known), c.AND(known, positive)
    elif name == "reply":
        known, positive, answer = p
        c.outputs = 1, c.choose(known, positive, answer)
    elif name == "select":
        has_direct, has_transfer, direct, transfer, fallback = p
        c.outputs = (c.choose(has_direct, direct, c.choose(has_transfer, transfer, fallback)),)
    elif name == "collide":
        c.outputs = (c.AND(*p),)
    else:
        raise KeyError(name)
    return c


def locations(mask):
    """Enumerate occupied addresses on a sparse parallel bus."""
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask ^= low


class Gates:
    def __init__(self, literal=False):
        self.calls = Counter()
        self.literal = literal
        self.probes = {}
        self.lanes = 0

    def run(self, name, *inputs, high=1):
        self.calls[name] += 1
        c = cell(name)
        result = c.run(inputs, high)
        if self.literal:
            # Replay every occupied lane of selected fits. The high rail sets
            # the width for gates with complements. Positive logic needs none.
            width = max(high, *inputs).bit_length()
            self.lanes += width
            for i in range(width):
                values = tuple((v >> i) & 1 for v in inputs)
                key = name, values
                if key not in self.probes:
                    self.probes[key] = c.literal(values)
                assert self.probes[key] == tuple((v >> i) & 1 for v in result)
        return result

    def inc(self, value):
        out = self.run("inc", *bits(value, WIDTH))
        assert not out[-1]
        return number(out[:-1])

    def greater(self, a, b):
        return self.run("greater", *bits(a, WIDTH), *bits(b, WIDTH))[0]

    def merge(self, a, b):
        return self.run("join", a, b)[0]

    def intersect(self, a, b):
        return self.run("meet", a, b)[0]

    def remove(self, a, b, high):
        return self.run("except_", a, b, high=high)[0]

    def rules(self, alternatives, high, block=0):
        any_seen = opposed = 0
        for seen, strong in alternatives.values():
            any_seen, opposed = self.run("union", any_seen, opposed, seen)
        return any_seen, {y:self.run("eligible", strong, opposed, block, high=high)[0]
                          for y, (_, strong) in alternatives.items()}


def certify():
    """Site simulation checks every tap, with selected scalar word operands."""
    tests = {}
    for name in NAMES:
        c = cell(name)
        if name in ("inc", "greater", "split", "eq"):
            width = 8 if name == "eq" else WIDTH
            top = (1 << width)-1
            values = dict(inc=[(v,) for v in (0, 1, 255, 32767, top-1, top)],
                          greater=[(1, 2), (0, 0), (top, 0), (top-1, top), (5, 4)],
                          split=[(1, 2, 2), (1, 1, 5), (3, 9, 5), (top, top, top)],
                          eq=[(0, 0), (top, top), (1, 2), (0, top)])[name]
            for vs in values:
                actual = number(c.literal(sum((bits(v, width) for v in vs), ())))
                if name == "inc":
                    expected = vs[0]+1
                elif name == "greater":
                    expected = vs[0] > vs[1]
                elif name == "eq":
                    expected = vs[0] == vs[1]
                else:
                    expected = 2*vs[0] <= min(vs[1:])
                assert actual == expected
            n = len(values)
        else:
            for p in product((0, 1), repeat=c.inputs):
                a, b, d, e, f = p+(0,)*(5-len(p))
                target = dict(join=(a or b,), meet=(a and b,), except_=(a and not b,),
                              observe=(a or d, b or (a and d)), union=(a or d, b or (a and d)),
                              eligible=(a and not (b or d),), scan=(not a, a and b),
                              reply=(1, b if a else d), select=(d if a else e if b else f,),
                              collide=(a and b,))
                assert c.literal(p) == target[name]
            n = 1 << c.inputs
        tests[name] = dict(**c.size(), literal_inputs=n)
    return tests
