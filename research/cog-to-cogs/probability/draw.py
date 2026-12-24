"""Compile integer draws and word operations from the archived switch pairs."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"plasticity"), str(HERE.parent/"meta-plasticity")]
from switches import equal
from pulse import Circuit, bits, number

MASK = (1 << 32)-1


def network(name, n=32):
    argc = 1 if name == "advance32" else 2
    c = Circuit(argc*n)
    a, b = c.pins[:n], c.pins[n:]
    if name == "advance32":
        # xorshift32. Zero is excluded both at initialization and after
        # folding an external input into the seed.
        assert n == 32
        x = c.select(equal(c, a, (0,)*n), bits(1, n), a)
        for k in (13, -17, 5):
            x = tuple(c.XOR(v, x[i-k]) if 0 <= i-k < n else v for i, v in enumerate(x))
        c.outputs = x
    elif name == "ticket":
        # Keep width(bound) low bits. Reject zero and values above bound.
        # Each allowed rank has the same number of nonzero preimages.
        mask, trial = 0, [0]*n
        for j in reversed(range(n)):
            mask = c.choose(b[j], 1, mask)
            trial[j] = c.AND(a[j], mask)
        c.outputs = c.select(c.greater(trial, b), (0,)*n, trial)
    elif name == "add32":
        c.outputs = c.add(a, b)
    elif name == "same32":
        c.outputs = equal(c, a, b),
    elif name == "above":
        c.outputs = c.greater(a, b),
    else:
        raise ValueError(name)
    return c, argc


def reference(name, a, b):
    if name == "advance32":
        a = a or 1
        a ^= (a << 13) & MASK
        a ^= a >> 17
        return a ^ ((a << 5) & MASK)
    if name == "ticket":
        rank = a % (1 << b.bit_length())
        return rank if rank <= b else 0
    return {"add32": (a+b) & MASK, "same32": a == b, "above": a > b}[name]


def compile_draw(out):
    small, _ = network("ticket", 6)
    for n in range(1, 64):
        freq = [0]*(n+1)
        for x in range(1, 64):
            rank = number(small.run(bits(x, 6)+bits(n, 6)))
            assert rank == reference("ticket", x, n)
            freq[rank] += 1
        assert set(freq[1:]) == {64 >> n.bit_length()}

    sizes = {}
    with (out/"draw.h").open("x") as f:
        for name in ("advance32", "ticket", "add32", "same32", "above"):
            c, argc = network(name)
            values = [0, 1, 2, 3, 31, 32, 33, 65535, 65536, 1 << 31, MASK-1, MASK]
            cases = [(a, b) for a in values for b in (values if argc == 2 else [0])]
            for i, (a, b) in enumerate(cases):
                pins = (bits(a, 32)+bits(b, 32))[:c.inputs]
                expected = reference(name, a, b)
                assert number(c.run(pins)) == expected
                if i % (len(cases)//len(values)+1) == 0 or i+1 == len(cases):
                    assert number(c.literal(pins)) == expected
            args = ", ".join(f"Word a{i}" for i in range(argc))
            print(f"inline Word {name}({args}) {{", file=f)
            pins = ["0u", "1u"] + [f"((a{i//32} >> {i%32}) & 1u)" for i in range(c.inputs)]
            for x, y, offset in c.ops:
                k = len(pins)
                op = "&" if offset == 2 else "^"
                print(f"  [[maybe_unused]] const Word p{k} = {pins[x]} {op} {pins[y]};", file=f)
                pins.append(f"p{k}")
            print("  return "+" | ".join(f"({pins[i]} << {j})" for j, i in enumerate(c.outputs))+";\n}", file=f)
            sizes[name] = dict(**c.size(), cases=len(cases))
    return dict(sizes=sizes, exhaustive_six_bit_draws=63*63)
