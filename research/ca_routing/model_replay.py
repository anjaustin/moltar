"""Offline feedback through the original scalar AIE reference. No device calls."""

import hashlib
import sys
from pathlib import Path

from fabric import ADD, TILES, Frame, Grid, gate, layout, schedule

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aie_file_input"))
import network_test as net

MIX = (6, 6, 16, -16, -16, 16) + (0,) * 10
FILTERS = [0] * net.FILTER_COUNT
for out, hidden, tap, gain in ((0, 0, 3, 8), (0, 1, 7, 8), (1, 1, 4, 16), (1, 2, 4, 16)):
    FILTERS[(8*out + hidden)*9 + tap] = gain


def expected_maps(p, b):
    """Independent binary scatter, including padding, duplicate and inactive channels."""
    first = bytearray(64*net.N)
    hidden = bytearray(16*net.N)
    result = bytearray(16*net.N)
    for k, (signal, switch) in enumerate(zip(p, b)):
        if not (signal or switch):
            continue
        y, x = divmod(k, net.WIDTH)
        pos = 16*(4*net.WIDTH*y + 2*x)
        first[pos+6] = first[pos+7] = signal
        first[pos+14] = first[pos+15] = switch
        j = 16*k
        h = 0 if signal and switch else (2 if signal else 4)
        hidden[j+h] = hidden[j+h+1] = 1
        result[j+1] = signal ^ switch
        if signal and switch and x+1 < net.WIDTH:
            result[j+16] = 1
        if signal and not switch and y:
            result[j-16*net.WIDTH] = 1
    return {"loop64": first, "loop65": hidden, "loop66": result}


def locations(grid):
    # The first tile touches the north and east image edges. One empty row
    # and column between tiles catch outgoing pulses before the next tick.
    w, h = grid.width, grid.height
    for top in range(0, net.HEIGHT-h+1, h+1):
        for left in range(net.WIDTH-w, -1, -(w+1)):
            yield [(top+h-1-y)*net.WIDTH + left+x for y in range(h) for x in range(w)]


def unpack(plane, sites):
    return sum(plane[k] << j for j, k in enumerate(sites))


def batch(cases, places, digest):
    """Each case is (frame, initial state). Only model outputs feed the next tick."""
    p = bytearray(net.N)
    b = bytearray(net.N)
    keep = bytearray(net.N)
    answers = [0]*len(cases)
    ticks = len(cases[0][0].inputs)
    for (frame, state), sites in zip(cases, places):
        if frame.grid != cases[0][0].grid or len(frame.inputs) != ticks:
            raise ValueError("mismatched batch geometry")
        for j, k in enumerate(sites):
            b[k] = (state >> j) & 1
            keep[k] = 1
    for t in range(ticks):
        for i, ((frame, _), sites) in enumerate(zip(cases, places)):
            event = frame.inputs[t]
            while event:
                bit = event & -event
                k = sites[bit.bit_length()-1]
                if p[k]:
                    raise ValueError("occupied input in replay")
                p[k] = 1
                event -= bit
            for j, (tick, site) in enumerate(frame.probes):
                if t == tick:
                    answers[i] |= p[sites[site]] << j
        maps = net.reference(p + b, MIX, FILTERS)
        for name, expected in expected_maps(p, b).items():
            if maps[name] != expected:
                raise ValueError(f"{name}: discrepancy at tick {t}")
            digest.update(maps[name])
        p = bytearray(maps["loop66"][::16])
        b = bytearray(maps["loop66"][1::16])
        # Only pulses can leave a rectangle. No local or inter-digit masking.
        for k, signal in enumerate(p):
            if signal and not keep[k]:
                p[k] = 0
    for i, ((frame, state), sites) in enumerate(zip(cases, places)):
        ref = frame.run(state)
        if (answers[i], unpack(b, sites), unpack(p, sites)) != (ref.answer, ref.state, 0):
            raise ValueError(f"wrong answer, state or pending pulse in case {i}")
    return ticks, answers


def stream():
    """Boot from zero, query 10,00 four times. No clears or state assignments."""
    events = []
    probes = []
    for site in (0, 0, 0, 3):
        events.extend([1 << site, 0, 0, 0, 0])
    for a in (1, 0)*4:
        f = gate(a, 0, late_b=4)
        probes.append((len(events)+6, 8))
        events.extend(f.inputs)
    return Frame(Grid(3, 3), tuple(events), tuple(probes))


def order(first, second):
    """Two timing symbols then the same (0,1) read, starting from zero."""
    frames = (gate(0, 0, late_b=first), gate(0, 0, late_b=second), gate(0, 1))
    return Frame(Grid(3, 3), tuple(t for f in frames for t in f.inputs),
                 ((6, 8), (18, 8), (30, 8)))


def main():
    logical, _, packed = net.encode(bytes(2*net.N), MIX, FILTERS)
    print("Logical coefficients:", hashlib.sha256(logical).hexdigest())
    print("Packed coefficients: ", hashlib.sha256(packed).hexdigest())
    digest = hashlib.sha256()
    total = 0

    def replay(name, cases):
        nonlocal total
        spots = list(locations(cases[0][0].grid))
        answers = []
        ticks = 0
        for i in range(0, len(cases), len(spots)):
            count, result = batch(cases[i:i+len(spots)], spots, digest)
            ticks += count
            answers.extend(result)
        total += ticks
        print(f"{name}: {len(cases)} cases, {ticks} full-plane ticks", flush=True)
        return answers

    for slot in (5, 4, 6):
        replay(f"3x3 B=0 at {slot}", [(gate(i & 1, i >> 1, late_b=slot), s)
                                     for s in range(512) for i in range(4)])
    replay("3x5 slices", [(schedule(1, i & 1, (i >> 1) & 1, i >> 2), s)
                          for s in TILES for i in range(8)])
    if replay("continuous stream", [(stream(), 0)]) != [0b01111000]:
        raise ValueError("incorrect AND, NOR, NAND, OR stream")
    if replay("order memory", [(order(4, 6), 0), (order(6, 4), 0)]) != [0, 4]:
        raise ValueError("incorrect timing history")
    word = schedule(9, 173, 107)
    results = replay("eight-bit programs", [(word, layout((op,)*8 + (ADD,))) for op in range(17)])
    if [results[op] for op in (6, 8, 14, ADD)] != [198, 41, 239, 280]:
        raise ValueError("incorrect word")
    if replay("17-bit carry", [(schedule(18, 131071, 1), layout((ADD,)*18))]) != [131072]:
        raise ValueError("incorrect carry")
    print(f"Verified {total} ticks, {total*net.N*96} model bytes; SHA-256 {digest.hexdigest()}")


if __name__ == "__main__":
    main()
