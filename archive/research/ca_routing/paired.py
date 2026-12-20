"""Two logical ticks per AIE frame, with fixed wiring across frames.

Programs start with all their data on one open field. After initialization
no injections, inter-board masks, observations or decisions feed the input.
This file is offline. The live launcher accepts only the pinned plan.
"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from native import (
    CLIENT,
    HERE,
    SOURCE,
    index,
    net,
    predict_maps,
    replay,
    require,
    serialized,
    sha,
)

DATA = HERE / "paired"
PLAN = "15621a8f08d6e0927e88fa22bf72020104b3e57ec4e55d9cff456cd93717b1ee"
CASES = (*[f"pair-{t:02d}" for t in range(5)], "disable-east", "repeat")
MIX = (16, 0, 16, -2, 16, -6, 16, -8, 16, -10, 0, 2, 0, 0, 0, 0)


def weights(name):
    # On input (4*i,32), the six active mixtures are the ramps
    # 4*max(i-t,0) at t=0,1,3,4,5 and the constant four.
    e = (0, 0, 0, 1, -1, 0)
    n = (1, -1, -1, 1, 0, 0)
    u = (1, -1, 0, -1, 1, 0)
    k = (0, 0, 0, 0, 0, 1)
    filters = [0]*net.FILTER_COUNT

    def add(out, tap, coeffs, scale):
        for j, a in enumerate(coeffs):
            filters[72*out+9*j+tap] += scale*a

    # P1, B1, second east/north departures, B1+P1, first east/north.
    for out, arrivals, turn, constant in ((0, 2, 0, 0), (1, 0, 4, 0), (2, 1, 2, -1),
                                          (3, 1, -2, 1), (4, 2, 4, 0)):
        add(out, 3, e, arrivals)
        add(out, 7, n, arrivals)
        add(out, 4, u, turn)
        add(out, 4, k, constant)
    add(5, 4, e, 4)
    add(6, 4, n, 4)
    if name == "disable-east":
        add(2, 4, k, -2)  # Only change -1 to -3 on the channel-2 constant.
    return filters


def trials():
    for x, y, query, cut in product(range(4), range(2), range(4), range(2)):
        yield x, y, query, cut, 11*(query+4*cut), 11*(x+4*y)


def initial():
    cells = bytearray(net.N)
    # Two arms reflected in the diagonal. Coordinates here count up from
    # the southwest. A mark on the west rail denotes initial occupancy.
    for x, y, query, cut, col, row in trials():
        for j in (0, 1):
            def put(a, b, turn, pulse=0, origin=(col, row), transpose=j):
                u, v = (a, b) if not transpose else (b, a)
                cells[index(origin[0]+u, origin[1]+v)] = 4*pulse+16*turn

            put(0, 8, 1-j, 1-y)                # delayed negative teacher
            put(1, 8, j, (x >> j) & 1)         # example gate
            put(2, 8, (1-j) ^ cut)             # exclusion record
            for a in range(3, 8):
                put(a, 8, 1-j)                 # working switch, output path
            for b in range(4, 8):
                put(3, b, j, int(b == 4) & (query >> j))
            for a, b in product(range(9), (9, 10)):
                put(a, b, 1-j)                 # guide discarded traffic away
    # Distinct 2x2 squares east of the programs. Program traffic cannot
    # reach the sampling sites in the first tick; no pulse can travel west.
    for i in range(512):
        k = index(97+2*(i % 12), 1+2*(i//12))
        for j, dest in enumerate((k, k-1, k+120)):
            cells[dest] = 4*((i >> (3*j)) & 7)
    return bytes(cells)+bytes([32])*net.N


def wire(raw):
    """Each variable input bit comes from one output bit. No boolean gate."""
    require(len(raw) == 16*net.N, "wrong paired output size")
    x = bytearray(2*net.N)
    x[net.N:] = bytes([32])*net.N
    for k in range(net.N):
        if k % 120:
            x[k] |= (raw[16*(k-1)+2] & 1) << 2
        if k+120 < net.N:
            x[k] |= (raw[16*(k+120)+3] & 1) << 3
        x[k] |= (raw[16*k+4] & 1) << 4
    return bytes(x)


def scatter(pixels, cut=False):
    """Independent per-pulse computation; no quantization or convolution."""
    p = bytearray(bool(v & 12) for v in pixels[:net.N])
    b = bytearray(v >> 4 for v in pixels[:net.N])
    out = bytearray(16*net.N)
    for t in (0, 1):
        pending = bytearray(net.N)
        for k, active in enumerate(p):
            if not active:
                continue
            if b[k]:
                if not (t and cut):
                    out[16*k+(2 if t else 5)] = 1
                if k % 120 != 119:
                    pending[k+1] = 1
            else:
                out[16*k+(3 if t else 6)] = 1
                if k >= 120:
                    pending[k-120] = 1
            b[k] ^= 1
        if not t:
            out[::16] = pending
            out[1::16] = b
            out[4::16] = bytes(a+c for a, c in zip(b, pending))
        p = pending
    if not cut:
        nxt = wire(out)
        require(all((bool(v & 12), v >> 4) == (p[k], b[k]) for k, v in enumerate(nxt[:net.N])),
                "incorrect output wiring")
    return out


class Chain:
    def __init__(self):
        self.start = initial()
        self.outputs = []

    @staticmethod
    def encode(name, pixels):
        return net.encode(pixels, MIX, weights(name))

    def inputs(self, name):
        t = len(self.outputs)
        require(t < len(CASES) and name == CASES[t], "out-of-order pair")
        if 0 < t < 5:
            return wire(self.outputs[-1])
        return self.start

    def accept(self, name, pixels, raw):
        require(pixels == self.inputs(name), "wrong paired input")
        require(raw == scatter(pixels, name == "disable-east"), "wrong departures or stored bits")
        self.outputs.append(raw)

    def score(self):
        require(len(self.outputs) == len(CASES), "incomplete pairs")
        a, cut_map, repeat = self.outputs[0], self.outputs[-2], self.outputs[-1]
        require(a == repeat, "wrong repeat")
        changes = [k for k, (v, w) in enumerate(zip(a, cut_map)) if v != w]
        require(changes and all(k % 16 == 2 and a[k] == 1 and not cut_map[k] for k in changes),
                "wrong coefficient effect")
        stats = Counter(changed=len(changes))
        pulses = []
        for raw in self.outputs[:5]:
            pulses.extend((bytes(e | n for e, n in zip(raw[5::16], raw[6::16])), raw[::16]))
        for x, y, query, cut, i, j in trials():
            exclusion = 0 if y else x
            live = 0 if cut else exclusion
            for r in (0, 1):
                k = index(i+2, j+8) if not r else index(i+8, j+2)
                w = k+1 if not r else k-120
                written = (exclusion >> r) & 1
                require([t for t, p in enumerate(pulses) if p[k]] == ([2] if written else []),
                        "missing or reactivated record")
                require(pulses[3][w] == (written and not cut) and pulses[4][w] == (query >> r) & 1,
                        "working copy received wrong pulse")
                stats["cut_writes" if cut else "writes"] += written
            sink = index(i+8, j+8)
            require(pulses[8][sink] == bool(live) and pulses[9][sink] == bool(query & ~live),
                    "incorrect early or late answer")
            stats["cut" if cut else "intact"] += 1
        return dict(stats)


def predict(name, pixels, factory=None):
    row, body = predict_maps(pixels, MIX, weights(name), factory)
    require(body.endswith(scatter(pixels, name == "disable-east")), "paired scalar mismatch")
    return row, body


def predictions(elf):
    from verify_tables import emulate
    factory = emulate(elf)
    chain = Chain()
    rows = {}
    for name in CASES:
        x = chain.inputs(name)
        rows[name], raw = predict(name, x, factory)
        if name in ("pair-00", "disable-east"):
            _, frame, patch = chain.encode(name, x)
            require(emulate(elf, yuyv=frame, patch=patch) == factory, "mock completion")
        chain.accept(name, x, raw[-16*net.N:])
    return {"client": CLIENT, "source": SOURCE, "frames": rows, "score": chain.score()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", type=Path, help="matched ELF, offline only")
    parser.add_argument("--directory", type=Path, default=DATA)
    args = parser.parse_args()
    if args.predict:
        data = predictions(args.predict)
        args.directory.mkdir(exist_ok=True)
        with (args.directory / "predictions.json").open("xb") as out:
            out.write(serialized(data))
        print(data["score"], sha(serialized(data)))
    else:
        replay(args.directory, digest=PLAN, cases=CASES, network=Chain, predictor=predict)
