"""Fixed outcome-to-table circuit and repeatable two-bit reader."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research/cog-to-cogs/generation"))
from pulse import Circuit, Grid, Program, Wire, number, simulate

PORTS = range(4)
WORDS = tuple(p for n in range(1, 5) for p in product(PORTS, repeat=n))
ACCESS = ((),) + WORDS[:20]


@lru_cache(None)
def learner():
    """No teacher input is available during wiring. Output 32 data and 8 audit taps."""
    c = Circuit(len(WORDS))
    y = {(): 0, **dict(zip(WORDS, c.pins))}

    def parity(pins):
        out = 0
        for pin in pins:
            out = c.XOR(out, pin)
        return out

    def any_high(pins):
        none = 1
        for pin in pins:
            none = c.AND(none, c.NOT(pin))
        return c.NOT(none)

    # For each current output find the first action whose observed consequences
    # include both 0 and 1. A one-hot mask or all zeros, separately per output.
    is_y = {p: (c.NOT(pin), pin) for p, pin in y.items()}
    chosen = {}
    for q in (0, 1):
        used = 0
        for x in PORTS:
            seen = [any_high(c.AND(is_y[p][q], is_y[p+(x,)][v]) for p in ACCESS)
                    for v in (0, 1)]
            take = c.AND(c.NOT(used), c.AND(*seen))
            chosen[q, x] = take
            used = c.XOR(used, take)

    # The extra bit is a predicted response to the selected action. Normalize
    # zero-output states relative to the empty word so reset always means 00.
    code = {}
    for p in ((),) + WORDS[:84]:
        extra = []
        for q in (0, 1):
            probe = parity(c.AND(chosen[q, x], y[p+(x,)] if q else
                                 c.XOR(y[p+(x,)], y[(x,)])) for x in PORTS)
            extra.append(c.AND(is_y[p][q], probe))
        code[p] = y[p], c.XOR(*extra)

    # First representative of each learned code supplies the transition row.
    table = []
    for s in range(4):
        used, reps = 0, []
        for p in ACCESS:
            d = code[p][1]
            match = c.AND(is_y[p][s & 1], d if s & 2 else c.NOT(d))
            first = c.AND(match, c.NOT(used))
            reps.append(first)
            used = c.XOR(used, first)
        for x in PORTS:
            for k in (0, 1):
                table.append(parity(c.AND(f, code[p+(x,)][k])
                                    for f, p in zip(reps, ACCESS)))
    c.outputs = tuple(table) + tuple(chosen.values())
    return c


# Left registers: visible answer at 0, hidden bit at 2, then 32 table bits.
# 4 state gates, 16 address gates, 4 isolated command ports.
TABLE, MATCH, ADDR, CMD = 4, 68, 76, 108
BOARDS = (Grid(2, 1),)*54 + (Grid(1, 1),)*4
N, TICKS = 112, 31


@lru_cache(None)
def frame(x, flip=False, cut=False):
    """No command resets the working pair. No writes to the learned table."""
    base, links = [0]*TICKS, []
    if x is not None:
        base[0] = 1 << (CMD+x)
    if flip:
        base[0] |= 1 << 2

    def both(a, b, t, site):
        for j, src in enumerate((a, b, b, a)):
            links.append(Wire(*src, t+j, site))
        return t+2, site+1

    for t in (1, 2, 28, 29):
        base[t] = 5
    for i in (0, 2):
        links.append(Wire(2, i+1, 4, i))  # clear the old working bit
    for s in range(4):
        match = both((3-(s & 1), 1), (3-(s >> 1), 3), 4, MATCH+2*s)
        for a in PORTS:
            j = 4*s+a
            addr = both(match, (0, CMD+a), 7, ADDR+2*j)
            for k in (0, 1):
                reg = TABLE+4*j+2*k
                for t in (10, 11):
                    links.append(Wire(*addr, t, reg))
                if not (cut and k):
                    links.append(Wire(11, reg+1, 12+j, 2*k))
    return Program(BOARDS, tuple(base), tuple(links)).check()


def field(table, s):
    return ((s & 1) | ((s & 2) << 1) |
            sum(((table >> i) & 1) << (TABLE+2*i) for i in range(32)))


def state(trace, table):
    end = trace[-1]
    s = (end.bits & 1) | ((end.bits >> 1) & 2)
    assert not end.pending
    assert (end.bits & sum(1 << i for i in range(0, CMD, 2))) == field(table, s)
    assert s == ((trace[29].active >> 1) & 1) | ((trace[29].active >> 2) & 2)
    return s


def step(table, s, x):
    """Reduced frame: the sole addressed pair of registers supplies both bits."""
    return (table >> (8*s + 2*x)) & 3


def check_reader():
    count = 0
    basis = [0, (1 << 32)-1] + [1 << j for j in range(32)]
    for x, flip, cut, s, table in product((None, *PORTS), (False, True),
                                         (False, True), range(4), basis):
        trace = simulate(frame(x, flip, cut), field(table, s))
        old = s ^ (2 if flip else 0)
        address = sum(((trace[9].active >> (ADDR+2*j+1)) & 1) << j for j in range(16))
        assert address == (0 if x is None else 1 << (4*old+x))
        want = 0 if x is None else step(table, old, x)
        assert state(trace, table) == (want & (1 if cut else 3))
        count += 1
    return count


def connected(labels, commands, cut=False):
    """One literal run from blank, with wires from the fit directly into memory."""
    c = learner()
    train, taps = c.layout()
    assert len(labels) == len(WORDS) and set(labels) <= {0, 1}
    base = [drive << N for drive in train.base]
    base[0] |= number(labels) << (N+2)
    links = [Wire(t, i+N, u, j+N) for t, i, u, j in train.links]
    for j, pin in enumerate(c.outputs[:32]):
        t, i = taps[pin]
        links.append(Wire(t, i+N, len(base), TABLE+2*j))
    base.extend([0, 0])
    start = len(base)
    for x, flip in commands:
        p = frame(x, flip, cut)
        off = len(base)
        base.extend(p.base)
        links.extend(Wire(t+off, i, u+off, j) for t, i, u, j in p.links)
    program = Program(BOARDS+train.boards, tuple(base), tuple(links)).check()
    trace = simulate(program)
    actual = [(trace[t].active >> (i+N)) & 1 for t, i in taps]
    assert actual == c._evaluate(labels, 1)
    table = number(actual[pin] for pin in c.outputs[:32])
    assert trace[start-1].bits & ((1 << N)-1) == field(table, 0)
    states, s = [], 0
    for n, (x, flip) in enumerate(commands):
        t = start+n*TICKS
        s = 0 if x is None else step(table, s ^ (2 if flip else 0), x)
        s &= 1 if cut else 3
        assert state(trace[t:t+TICKS], table) == s
        states.append(s)
    return dict(table=table, states=states, taps=len(taps), ticks=len(base),
                copies=len(links), sites=sum(g.size for g in program.boards))
