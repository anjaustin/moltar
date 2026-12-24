"""An experimental second stage. The existing vocabulary and rows stay fixed."""
from functools import lru_cache
from itertools import product

from gates import Circuit, either, locations


@lru_cache(None)
def cell(name):
    if name == "store":
        c = Circuit(5)
        occupied, arrived, first, last, new = c.pins
        c.outputs = c.choose(occupied, first, new), c.choose(arrived, new, last)
    elif name == "teach":
        c = Circuit(4)
        old, recent, a, b = c.pins
        c.outputs = (c.AND(old, c.NOT(c.AND(b, c.NOT(a)))),
                     c.AND(recent, c.NOT(c.AND(a, c.NOT(b)))))
    elif name == "read":
        c = Circuit(7)
        old, recent, empty, same, first, last, fallback = c.pins
        unique = c.XOR(old, recent)
        ready = either(c, same, unique)
        selected = c.choose(same, first, c.choose(old, first, last))
        c.outputs = (c.choose(empty, fallback, c.AND(ready, selected)),)
    else:
        raise KeyError(name)
    return c


def certify():
    costs = {}
    for name in ("store", "teach", "read"):
        c = cell(name)
        for pins in product((0, 1), repeat=c.inputs):
            a, b, x, y, u, v, z = pins+(0,)*(7-len(pins))
            if name == "store":
                expected = (x if a else u, u if b else y)
            elif name == "teach":
                expected = (a and (x or not y), b and (y or not x))
            else:
                value = u if y else 0 if a == b else u if a else v
                expected = (z if x else value,)
            assert c.literal(pins) == expected
        costs[name] = dict(**c.size(), literal_inputs=2**c.inputs)
    return costs


class Order:
    def __init__(self, model):
        self.model = model
        self.high = model.outputs
        self.next = {i:{} for i in model.rows}
        for key, row in model.rows.items():
            for bank in (row.direct, row.transfer):
                for y, cues in bank.items():
                    for x in locations(cues):
                        assert key not in self.next[x]
                        self.next[x][key] = 1 << y
        self.keys = sorted({key for edges in self.next.values() for key in edges})
        self.policy = {}
        self.checks = 0
        self.reset()

    def reset(self):
        self.first, self.last = {}, {}
        self.sequence = []
        self.cut = None
        self.current = 0

    def start(self, local):
        self.local = local
        self.policy = {k:(1, 1) for k in (self.keys if local else [None])}
        self.witnesses = []

    def advance(self, x):
        self.current = x
        self.sequence.append(x)
        for key, new in self.next.get(x, {}).items():
            a, b = self.first.get(key, 0), self.last.get(key, 0)
            f, r = cell("store").run((self.high if a else 0, self.high, a, b, new), self.high)
            self.first[key], self.last[key] = f, r
            assert f == (a or new) and r == new

    def pair(self):
        k = self.current
        a, b = self.first.get(k, 0), self.last.get(k, 0)
        # Reconstruct the ordered votes from scratch for the audit.
        def trace(xs):
            return [self.next[x][k] for x in xs if x in self.next and k in self.next[x]]
        votes = trace(self.sequence[:self.cut])
        if self.cut is not None:
            votes = votes[::-1]+trace(self.sequence[self.cut:])
        if votes:
            assert (a, b) == (votes[0], votes[-1])
        else:
            assert a == b == 0
        self.checks += 1
        return a, b

    def teach(self, record):
        self.reset()
        for word in (*self.model.codec.split(record)[0], None):
            y = 0 if word is None else self.model.address[word]
            a, b = self.pair()
            key = self.current if self.local else None
            if key in self.policy:
                u, v = self.policy[key]
                left = (a >> y) & 1
                right = (b >> y) & 1
                after = cell("teach").run((u, v, left, right))
                if left != right:
                    self.witnesses.append((self.current, left, right))
                assert after == (u and not (a != 1 << y == b), v and not (b != 1 << y == a))
                self.policy[key] = after
            if y:
                self.advance(y)

    def generate(self, prompt, swap):
        self.reset()
        for w in self.model.codec.split(prompt)[0]:
            self.advance(self.model.address.get(w, -1))
        if swap:
            self.first, self.last = self.last, self.first
            self.cut = len(self.sequence)
        visited, emitted = set(), []
        while True:
            k = self.current
            state = k, tuple(self.first.items()), tuple(self.last.items())
            if state in visited:
                return "cycle", emitted
            visited.add(state)
            if k not in self.model.rows:
                return "missing", emitted
            a, b = self.pair()
            u, v = self.policy.get(k if self.local else None, (1, 1))
            fallback = 1 << self.model.rows[k].best
            h = self.high
            y, = cell("read").run((u*h, v*h, int(not a)*h, int(a == b)*h, a, b, fallback), h)
            assert y == (fallback if not a else a if a == b else 0 if u == v else a if u else b)
            if not y:
                return "conflict", emitted
            token, = locations(y)
            if not token:
                return "end", emitted
            emitted.append(self.model.words[token])
            self.advance(token)
