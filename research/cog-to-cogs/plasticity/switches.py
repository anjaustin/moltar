"""Compile ordinary switch pairs and the nine-site feedback program for sparse replay."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream import HERE, ROOT, digest, framing, save, sources
from control import BOARD, D, U, Program, Wire, controller, simulate, writable
from pulse import Circuit


def training_sources():
    directory = ROOT/"archive/research/ca_routing"
    return framing() | sources([HERE/"switches.py", HERE/"fabric.cpp", HERE/"train.py",
                                HERE.parent/"write-control"/"control.py",
                                directory/"learn.py", directory/"fabric.py"])


def transaction(left_won, feedback):
    """One connected circuit: read, challenge, read, undo, optional controller.

    Only the winner pin and controller enable are supplied. All other drives
    depend on arriving pulses or the fixed clock, never a switch orientation.
    """
    mux = Circuit(3)
    before, after, want = mux.pins
    lost = mux.XOR(before, want)
    change_sensitivity = mux.XOR(after, want)
    undo = mux.AND(mux.NOT(lost), change_sensitivity)
    mux.outputs = undo, change_sensitivity
    logic, taps = mux.layout()
    base = list(U.inputs + D.inputs + U.inputs)
    start = len(base)
    off = BOARD.size
    base.extend(mask << off for mask in logic.base)
    base[start] |= left_won << (off+want)
    ((tick, site),) = U.probes
    links = [Wire(tick, site, start, off+before),
             Wire(tick+len(U.inputs)+len(D.inputs), site, start, off+after)]
    links.extend(Wire(t+start, i+off, later+start, j+off) for t, i, later, j in logic.links)

    def tap(pin):
        t, i = taps[pin]
        return t+start, i+off

    def transmit(word, enable, connected=True):
        for mask in word:
            for k in range(BOARD.size):
                if connected and (mask >> k) & 1:
                    links.append(Wire(*tap(enable), len(base), k))
            base.append(0)

    transmit(D.inputs, undo)
    control = controller()
    offset = len(base)
    transmit(control.base, change_sensitivity, feedback)
    links.extend(Wire(t+offset, i, later+offset, j) for t, i, later, j in control.links)
    p = Program((BOARD, *logic.boards), tuple(base), tuple(links)).check()
    return p, tap(undo), tap(change_sensitivity)


def boards():
    """Cache exact transitions from the tick simulator, including unused orientations."""
    states = {0}
    switch = controller()
    while True:
        new = states | {D.run(s).state for s in states} | {simulate(switch, s)[-1].bits for s in states}
        if new == states:
            break
        states = new
    tables = []
    for feedback, left_won in product((0, 1), repeat=2):
        p, undo, control = transaction(left_won, feedback)
        rows = {}
        for s in sorted(states):
            trace = simulate(p, s)
            final = trace[-1].bits & BOARD.full
            assert final in states
            def pulse(tap):
                t, i = tap
                return (trace[t].active >> i) & 1
            won = U.query(s) == left_won
            restore = pulse(undo)
            launch = feedback & pulse(control)
            assert restore == (won and writable(s))
            assert launch == (feedback and (won == writable(s)))
            assert U.query(final) == (left_won if writable(s) else U.query(s))
            assert writable(final) == (not won if feedback else writable(s))
            rows[s] = dict(final=final, undo=restore, launch=launch)
        tables.append(dict(enabled=feedback, left_won=left_won, ticks=len(p.base),
                           sites=sum(g.size for g in p.boards), copies=len(p.links), rows=rows))
    return states, tables


def equal(c, a, b):
    result = 1
    for i, j in zip(a, b, strict=True):
        result = c.AND(result, c.NOT(c.XOR(i, j)))
    return result


def network(name):
    widths = {"increment": (32,), "promote": (32,)*4, "choose": (32, 32, 1),
              "credit": (32,)*3, "divide": (32, 32, 1, 1)}[name]
    c = Circuit(sum(widths))
    it = iter(c.pins)
    words = [tuple(next(it) for _ in range(n)) for n in widths]
    missing = (1,)*32
    if name == "increment":
        carry, out = 1, []
        for k, pin in enumerate(words[0]):
            out.append(c.XOR(pin, carry))
            if k < 31:
                carry = c.AND(pin, carry)
        c.outputs = tuple(out)
    elif name == "promote":
        count, peak, first, incumbent_first = words
        c.outputs = (c.greater(count, peak, c.greater(incumbent_first, first)),)
    elif name == "choose":
        a, b, (prefer_a,) = words
        # An absent proposal may never displace a present one.
        left = c.choose(equal(c, b, missing), 1, c.AND(prefer_a, c.NOT(equal(c, a, missing))))
        c.outputs = c.select(left, a, b)
    elif name == "credit":
        a, b, outcome = words
        both = c.AND(c.NOT(equal(c, a, missing)), c.NOT(equal(c, b, missing)))
        x, y = equal(c, a, outcome), equal(c, b, outcome)
        report = c.AND(both, c.XOR(x, y))
        c.outputs = c.AND(report, x), c.AND(report, y)
    elif name == "divide":
        prior, outcome, (older,), (branched,) = words
        different = c.NOT(equal(c, prior, outcome))
        occupied = c.NOT(equal(c, prior, missing))
        c.outputs = (c.AND(c.AND(older, c.NOT(branched)), c.AND(occupied, different)),)
    return c, widths


def emit(f, name):
    """Emit every AND/XOR tap of Circuit.run. Clang can optimize the fixed netlist."""
    c, widths = network(name)
    args = ", ".join(f"Word a{i}" for i in range(len(widths)))
    print(f"inline Word {name}({args}) {{", file=f)
    pins = ["0u", "1u"]
    for i, n in enumerate(widths):
        pins.extend(f"((a{i} >> {k}) & 1u)" for k in range(n))
    for x, y, offset in c.ops:
        k = len(pins)
        op = "&" if offset == 2 else "^"
        print(f"  const Word p{k} = {pins[x]} {op} {pins[y]};", file=f)
        pins.append(f"p{k}")
    result = " | ".join(f"({pins[pin]} << {j})" for j, pin in enumerate(c.outputs))
    print(f"  return {result};\n}}", file=f)
    return c.size()


def compile_switches(directory):
    states, tables = boards()
    sizes = {}
    with (directory/"switches.h").open("x") as f:
        for name in ("increment", "promote", "choose", "credit", "divide"):
            sizes[name] = emit(f, name)
        # Index by the actual nine switch orientations. Unreachable addresses
        # are invalid; neither the Python nor the C++ clock chooses an action.
        print("struct Action { Word state, undo, launch; };", file=f)
        print("struct Board { Word left, open; Action update[2][2]; };", file=f)
        print("constexpr Board board[] = {", file=f)
        for s in range(BOARD.full+1):
            if s not in states:
                print("{2,2,{}},", file=f)
                continue
            print("{", U.query(s), ",", int(writable(s)), ", {", file=f)
            for enabled in (0, 1):
                print("{", file=f)
                for left in (0, 1):
                    r = tables[2*enabled+left]["rows"][s]
                    print("{%d,%d,%d}," % (r["final"], r["undo"], r["launch"]), file=f)
                print("},", file=f)
            print("}},", file=f)
        print("};", file=f)
    save(directory/"circuits.json", dict(sizes=sizes, feedback=tables,
                                         header=digest(directory/"switches.h")))
