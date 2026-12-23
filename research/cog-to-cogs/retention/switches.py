"""Repeatable cellular transition and learning programs. No model or device."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "archive/research/ca_routing"))
from learn import Grid, Program, Wire, simulate


def active(trace, tick, site):
    return (trace[tick].active >> site) & 1


def one_return():
    """Two sites, one fixed return. Columns of each result are old bits 0 and 1."""
    result = {}
    for connected in (False, True):
        links = (Wire(1, 1, 2, 0),) if connected else ()
        rows = {}
        for name, write, data in (("clear", 1, 0), ("set", 1, 1),
                                  ("keep", 0, 0), ("flip", 0, 1)):
            # A pair of pulses reads without disturbing the left switch.
            base = (write, write, 0, data, 1, 1, 0)
            p = Program((Grid(2, 1),), base, links).check()
            observed = []
            for old in range(4):
                trace = simulate(p, old)
                out = active(trace, 5, 1)
                assert out == trace[-1].bits & 1
                observed.append(out)
            assert observed[:2] == observed[2:]
            rows[name] = observed[:2]
        result["connected" if connected else "cut"] = rows
    return result


# Left sites hold data. The right site of each pair has no outgoing neighbor.
# The final six sites are isolated input ports.
STATE, TABLE, ADDRESS, CREDIT, DIFF, VALID = 0, 2, 18, 34, 50, 52
WORD, LABEL, TEACH = 54, 58, 59
BOARDS = (Grid(2, 1),)*27 + (Grid(1, 1),)*6
TICKS = 30
MODES = ("intact", "no_update", "wrong_address", "no_clear")


@lru_cache(None)
def frame(token, label, mode="intact"):
    """Neither the switches nor the desired transition table select a wire."""
    if (token not in (None, 0, 1, 2, 3) or label not in (None, 0, 1)
            or mode not in MODES or (token is None and label is not None)):
        raise ValueError("invalid symbol, feedback or wiring")
    base = [0]*TICKS
    links = []

    def send(source, time, dest):
        links.append(Wire(*source, time, dest))

    def conjunction(a, b, t, site):
        # On a blank left switch, [a,b,b,a] yields a AND b, restoring it.
        for offset, source in enumerate((a, b, b, a)):
            send(source, t + offset, site)
        return t+2, site+1

    # Enter a word by position. With every word port silent, reset working state.
    if token is not None:
        base[0] |= 1 << (WORD + token)
    for t in (0, 1, 17, 18):
        base[t] |= 1 << STATE
    if mode != "no_clear" or token is None:
        send((1, STATE+1), 3, STATE)

    # A probe at times 1 and 2 exposes state and complement, respectively.
    addresses = []
    for j in range(8):
        flag = (2-j//4, STATE+1)
        addr = conjunction(flag, (0, WORD + j%4), 3, ADDRESS + 2*j)
        addresses.append(addr)
        register = TABLE + 2*j
        send(addr, 6, register)
        send(addr, 7, register)
        # Only the selected entry can emit a 1. Use distinct arrival times.
        send((7, register+1), 9+j, STATE)

    # The prediction is visible at tick 18, before either teaching port fires.
    if label is not None:
        base[19] = (1 << TEACH) | (label << LABEL)
    for t in (19, 24):
        send((18, STATE+1), t, DIFF)
    for t in (20, 23):
        send((19, LABEL), t, DIFF)
    for t in (21, 22):
        base[t] = 1 << DIFF
    # [prediction,label,1,1,label,prediction] gives XOR and restores the gate.
    error = conjunction((19, TEACH), (22, DIFF+1), 23, VALID)
    for j, addr in enumerate(addresses):
        change = conjunction(addr, error, 25, CREDIT + 2*j)
        if mode != "no_update":
            k = j ^ 4 if mode == "wrong_address" else j
            send(change, 28, TABLE + 2*k)
    return Program(BOARDS, tuple(base), tuple(links)).check()


def field(table, state):
    return state | sum(((table >> j) & 1) << (TABLE + 2*j) for j in range(8))


def observe(trace):
    """Read out a completed frame for the audit; no readout drives a later site."""
    last = trace[-1]
    assert not last.pending
    assert not any((last.bits >> i) & 1 for i in range(ADDRESS, WORD, 2))
    s = active(trace, 18, STATE+1)
    assert s == (last.bits & 1)
    return sum(((last.bits >> (TABLE + 2*j)) & 1) << j for j in range(8)), s


def certify():
    """Exhaust all functional input states. Keep the measured transition table."""
    steps = {}
    inputs = [(None, None)] + list(product(range(4), (None, 0, 1)))
    for mode, table, old in product(MODES, range(256), range(2)):
        for token, label in inputs:
            p = frame(token, label, mode)
            trace = simulate(p, field(table, old))
            new, out = observe(trace)
            address = sum(active(trace, 5, ADDRESS+2*j+1) << j for j in range(8))
            if token is None:
                assert (address, new, out) == (0, table, 0)
            else:
                j = 4*old + token
                assert address == 1 << j
                prediction = ((table >> j) & 1) ^ (old if mode == "no_clear" else 0)
                wrong = label is not None and label != prediction
                assert active(trace, 25, VALID+1) == wrong
                k = j ^ 4 if mode == "wrong_address" else j
                correction = (1 << k) if wrong and mode != "no_update" else 0
                assert (new, out) == (table ^ correction, prediction)
            steps[mode, table, old, token, label] = new, out
    return steps


def continuous(stream, mode="intact", initial=0):
    """A single execution with every drive preloaded and no host state resets."""
    base, links = [], []
    for x, y in stream:
        p = frame(x, y, mode)
        offset = len(base)
        base.extend(p.base)
        links.extend(Wire(a+offset, i, b+offset, j) for a, i, b, j in p.links)
    trace = simulate(Program(BOARDS, tuple(base), tuple(links)).check(), initial)
    return [observe(trace[t:t+TICKS]) for t in range(0, len(base), TICKS)]


def inventory():
    return dict(sites=sum(g.size for g in BOARDS), ticks=TICKS,
                copies={m: len(frame(0, 0, m).links) for m in MODES},
                reset_copies=len(frame(None, None).links),
                prediction=18, teacher=19, error=25, write=28)
