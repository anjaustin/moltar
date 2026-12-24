"""Compile the selection court and credit rule from AND/XOR switch pairs.

Each circuit is checked against a plain reference on the netlist, then on
the archived tick simulator with every site and tick. Training seals the
same header. From the repository root:

    python3.12 -IBS research/cog-to-cogs/meta-plasticity/circuits.py
"""
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"plasticity"))
from switches import equal  # also prepares the archived import paths
from pulse import Circuit

MARGIN = 2
NAMES = ("width", "credit4", "decide")


def either(c, a, b):
    return c.XOR(c.XOR(a, b), c.AND(a, b))


def every(c, pins):
    result = 1
    for pin in pins:
        result = c.AND(result, pin)
    return result


def any_pin(c, pins):
    result = 0
    for pin in pins:
        result = either(c, result, pin)
    return result


def leader(c, scores, avail):
    """Pins (low, high, stable): the one available score at least MARGIN above the rest."""
    width = len(scores[0])
    assert MARGIN == 2 and width >= 2
    # An absent candidate keeps a zero score and can neither lead nor block.
    masked = [c.select(avail[j], scores[j], (0,)*width) for j in range(4)]
    stable = []
    for l in range(4):
        reduced = c.add(masked[l], (0,)+(1,)*(width-1))  # score - 2 in two's complement
        enough = any_pin(c, masked[l][1:])               # score >= 2
        leads = [c.NOT(c.greater(masked[j], reduced)) for j in range(4) if j != l]
        stable.append(every(c, [enough, *leads]))
    return any_pin(c, [stable[1], stable[3]]), any_pin(c, [stable[2], stable[3]]), any_pin(c, stable)


def build(name, width=32):
    if name == "width":
        c = Circuit(32)
        result = (0,)*6
        for value, pin in enumerate(c.pins, 1):
            result = c.select(pin, tuple((value >> b) & 1 for b in range(6)), result)
        c.outputs = result
        return c
    if name == "credit4":
        c = Circuit(5*width+4)
        pins = iter(c.pins)
        values = [tuple(next(pins) for _ in range(width)) for _ in range(4)]
        outcome = tuple(next(pins) for _ in range(width))
        avail = tuple(next(pins) for _ in range(4))
        differ = any_pin(c, [c.AND(c.AND(avail[j], avail[k]), c.NOT(equal(c, values[j], values[k])))
                             for j in range(4) for k in range(j+1, 4)])
        c.outputs = tuple(c.AND(differ, c.AND(avail[j], equal(c, values[j], outcome))) for j in range(4))
        return c
    if name == "decide":
        c = Circuit(8*width+6)
        pins = iter(c.pins)
        address = [tuple(next(pins) for _ in range(width)) for _ in range(4)]
        group = [tuple(next(pins) for _ in range(width)) for _ in range(4)]
        avail = tuple(next(pins) for _ in range(4))
        default = (next(pins), next(pins))
        a, b = leader(c, address, avail), leader(c, group, avail)
        chosen = c.select(either(c, a[2], b[2]), c.select(a[2], a[:2], b[:2]), default)
        c.outputs = (*chosen, a[2], c.AND(c.NOT(a[2]), b[2]))
        return c
    raise ValueError(name)


def reference_leader(scores, avail):
    for l in range(4):
        if avail[l] and scores[l] >= MARGIN and all(
                j == l or not avail[j] or scores[l]-MARGIN >= scores[j] for j in range(4)):
            return l
    return None


def bits(value, width):
    return tuple((value >> k) & 1 for k in range(width))


def reference(name, width, values):
    def word(offset, n):
        return sum(bit << k for k, bit in enumerate(values[offset:offset+n]))
    if name == "width":
        return bits(word(0, 32).bit_length(), 6)
    if name == "credit4":
        v = [word(k*width, width) for k in range(4)]
        y, avail = word(4*width, width), values[5*width:5*width+4]
        present = [j for j in range(4) if avail[j]]
        differ = any(v[j] != v[k] for n, j in enumerate(present) for k in present[n+1:])
        return tuple(int(differ and v[j] == y) if j in present else 0 for j in range(4))
    address = [word(k*width, width) for k in range(4)]
    group = [word(4*width+k*width, width) for k in range(4)]
    avail = values[8*width:8*width+4]
    default = values[8*width+4]+2*values[8*width+5]
    chosen, specific, pooled = reference_leader(address, avail), 1, 0
    if chosen is None:
        chosen = reference_leader(group, avail)
        specific, pooled = 0, int(chosen is not None)
    chosen = default if chosen is None else chosen
    return chosen & 1, chosen >> 1, specific, 0 if specific else pooled


def verify():
    """Netlist and tick simulator against the reference, before any data."""
    rng = random.Random(20261224)
    report = {}
    values = [0, 1, 2, 3, *[2**k+d for k in range(31) for d in (-1, 0, 1)], *[rng.getrandbits(32) for _ in range(64)]]
    c = build("width")
    for value in values:
        case = bits(value, 32)
        assert c.run(case) == reference("width", 32, case), value
    for value in values[::7]:
        case = bits(value, 32)
        assert c.literal(case) == reference("width", 32, case), value
    report["width"] = dict(netlist=len(values), ticksim=len(values[::7]))
    for name in ("credit4", "decide"):
        counts = {}
        for width, random_cases in ((2, 20000 if name == "decide" else 0), (32, 200)):
            c = build(name, width)
            n = (5*width+4) if name == "credit4" else (8*width+6)
            # Two-bit credit: every combination. Others: uniform random bits, so
            # availability and defaults take every pattern many times.
            exhaustive = 0 if random_cases else 1 << n
            cases = [bits(m, n) for m in range(exhaustive)]
            cases += [bits(rng.getrandbits(n), n) for _ in range(random_cases)]
            for case in cases:
                assert c.run(case) == reference(name, width, case), (name, width, case)
            simulator = cases[::max(1, len(cases)//24)]
            for case in simulator:
                assert c.literal(case) == c.run(case), (name, width, case)
            counts[f"width{width}"] = dict(netlist=len(cases), ticksim=len(simulator))
        report[name] = counts
    return report


def emit(f, name, widths):
    c = build(name)
    args = ", ".join(f"Word a{i}" for i in range(len(widths)))
    print(f"inline Word {name}({args}) {{", file=f)
    pins = ["0u", "1u"]
    for i, n in enumerate(widths):
        pins.extend(f"((a{i} >> {k}) & 1u)" for k in range(n))
    for x, y, offset in c.ops:
        k = len(pins)
        # Every tap is emitted, including ones no later tap reads.
        print(f"  [[maybe_unused]] const Word p{k} = {pins[x]} {'&' if offset == 2 else '^'} {pins[y]};", file=f)
        pins.append(f"p{k}")
    print("  return "+" | ".join(f"({pins[pin]} << {j})" for j, pin in enumerate(c.outputs))+";\n}", file=f)
    return c.size()


def compile_header(out):
    sizes = {}
    with (out/"court.h").open("x") as f:
        sizes["width"] = emit(f, "width", (32,))
        sizes["credit4"] = emit(f, "credit4", (32,)*5+(1,)*4)
        sizes["decide"] = emit(f, "decide", (32,)*8+(1,)*6)
    return sizes


if __name__ == "__main__":
    print(verify())
