"""Boolean circuits made from blank horizontal switch pairs and timed copies.

Every pair receives [a, b, 1]. Read the right site at offset 2 for AND,
or at 3 for XOR. No signal from the right site can reach the left one.
The batched evaluator packs independent copies into bits of Python integers.
"""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "archive/research/ca_routing"))
from learn import Grid, Program, Wire, simulate


def bits(value, width):
    if not 0 <= value < 1 << width:
        raise ValueError("word does not fit")
    return tuple((value >> i) & 1 for i in range(width))


def number(word):
    return sum(b << i for i, b in enumerate(word))


def planes(values, width):
    """Little-endian bit planes, one independent case per byte."""
    return tuple(int.from_bytes(bytes((v >> i) & 1 for v in values), "little")
                 for i in range(width))


def unpack(word, lanes):
    return tuple(map(number, zip(*(p.to_bytes(lanes, "little") for p in word))))


def ones(lanes):
    return int.from_bytes(b"\1" * lanes, "little")


class Circuit:
    """Pin 0 is silent, 1 is a pulse. All pin numbers are fixed before data arrive."""

    def __init__(self, inputs):
        self.inputs = inputs
        self.pins = tuple(range(2, inputs + 2))
        self.ops = []

    def _tap(self, a, b, offset):
        self.ops.append((a, b, offset))
        return self.inputs + 1 + len(self.ops)

    def AND(self, a, b):
        return self._tap(a, b, 2)

    def XOR(self, a, b):
        return self._tap(a, b, 3)

    def NOT(self, a):
        return self.XOR(a, 1)

    def choose(self, flag, yes, no):
        """Multiplex one bit. Neither input can influence the circuit layout."""
        return self.XOR(no, self.AND(flag, self.XOR(yes, no)))

    def select(self, flag, yes, no):
        assert len(yes) == len(no)
        return tuple(self.choose(flag, a, b) for a, b in zip(yes, no))

    def greater(self, a, b, tie=0):
        """Unsigned little-endian words. Higher bits override lower differences."""
        assert len(a) == len(b)
        take = tie
        for x, y in zip(a, b):
            take = self.choose(self.XOR(x, y), x, take)
        return take

    def add(self, a, b):
        """Fixed width. Callers bound the sum before choosing the width."""
        assert len(a) == len(b)
        carry, out = 0, []
        for x, y in zip(a, b):
            xy = self.XOR(x, y)
            out.append(self.XOR(xy, carry))
            carry = self.XOR(self.AND(x, y), self.AND(xy, carry))
        return tuple(out)

    def _evaluate(self, values, high):
        assert len(values) == self.inputs
        state = [0, high, *values]
        for i, j, offset in self.ops:
            a, b = state[i], state[j]
            # After a, the left switch points east iff a. After b, iff a XOR b.
            state.append((a & b) if offset == 2 else (a ^ b))
        return state

    def run(self, values, high=1):
        state = self._evaluate(values, high)
        return tuple(state[i] for i in self.outputs)

    @lru_cache(None)
    def layout(self):
        """Compile the very same operations into the archived tick simulator."""
        n = self.inputs + 2
        taps = [(0, i) for i in range(n)]
        boards = (Grid(1, 1),) * n + (Grid(2, 1),) * len(self.ops)
        drives, links = [2], []
        for k, (i, j, offset) in enumerate(self.ops):
            left = n + 2*k
            t = 1 + max(taps[i][0], taps[j][0])
            while len(drives) < t+4:
                drives.append(0)
            links.extend((Wire(*taps[i], t, left), Wire(*taps[j], t+1, left)))
            drives[t+2] |= 1 << left
            taps.append((t + offset, left + 1))
        return Program(boards, tuple(drives), tuple(links)).check(), taps

    def literal(self, values):
        """Run all sites, including unused exits. Compare every tap, not just output."""
        assert set(values) <= {0, 1}
        program, taps = self.layout()
        base = (2 | (number(values) << 2),) + program.base[1:]
        trace = simulate(replace(program, base=base))
        actual = [(trace[t].active >> i) & 1 for t, i in taps]
        assert actual == self._evaluate(values, 1)
        return tuple(actual[i] for i in self.outputs)

    def size(self):
        program, _ = self.layout()
        return dict(sites=sum(b.size for b in program.boards),
                    ticks=len(program.base), copies=len(program.links),
                    and_taps=sum(t == 2 for _, _, t in self.ops),
                    xor_taps=sum(t == 3 for _, _, t in self.ops))
