"""Live clocked connections between four CPU AIE-model rectangles per history.

The scalar convolution supplies all switch and occupancy updates. The host
supplies the clock, open edges, input encoders, sample delays and fan-out.
"""

import hashlib
from collections import Counter
from itertools import product

from model_replay import FILTERS, MIX, expected_maps, net, unpack
from reconsider import BOARDS, H, M, S, W, boot, observe
from test_prior import PAIRS, word


def layout(count):
    """Pack three strips with one empty column and row between neighbors."""
    sites = [[None]*4 for _ in range(count)]
    top = 0
    for boards in ((M,), (S,), (H, W)):
        grid = BOARDS[boards[0]]
        width, height = grid.width, grid.height
        across = (net.WIDTH+1)//(width+1)
        for k, (i, board) in enumerate(product(range(count), boards)):
            row, col = divmod(k, across)
            first = (top+row*(height+1)+height-1)*net.WIDTH+col*(width+1)
            sites[i][board] = tuple(first+x-net.WIDTH*y
                                    for y in range(height) for x in range(width))
        top += ((count*len(boards)+across-1)//across)*(height+1)
    if top-1 > net.HEIGHT:
        raise ValueError("batch does not fit")
    return sites


def pop(x):
    return sum((x >> i) & 1 for i in range(x.bit_length()))


class Plane:
    def __init__(self, count):
        self.sites = layout(count)
        self.keep = {k for machine in self.sites for tile in machine for k in tile}
        self.p = bytearray(net.N)
        self.b = bytearray(net.N)
        self.ticks = self.size = 0
        self.digest = hashlib.sha256()

    def tick(self):
        maps = net.reference(self.p + self.b, MIX, FILTERS)
        for name, ref in expected_maps(self.p, self.b).items():
            if maps[name] != ref:
                raise ValueError(f"{name}: mismatch at tick {self.ticks}")
            self.digest.update(maps[name])
            self.size += len(maps[name])
        self.p = bytearray(maps["loop66"][::16])
        self.b = bytearray(maps["loop66"][1::16])
        for k, value in enumerate(self.p):
            if value and k not in self.keep:
                self.p[k] = 0
        self.ticks += 1

    def frame(self, plans):
        """Dispatch copies when sampled, before any future values exist."""
        n = len(plans[0].base)
        if len(plans) != len(self.sites) or any(len(f.base) != n for f in plans):
            raise ValueError("misaligned batch")
        events = [[list(row) for row in f.base] for f in plans]
        outputs = [[] for _ in range(n)]
        for i, f in enumerate(plans):
            for slot in f.links:
                for link in slot:
                    outputs[link.tick].append((i, link))
        logs = [[] for _ in plans]
        for t in range(n):
            for i, tiles in enumerate(self.sites):
                for mask, tile in zip(events[i][t], tiles):
                    while mask:
                        bit = mask & -mask
                        k = tile[bit.bit_length()-1]
                        if self.p[k]:
                            raise ValueError("occupied input")
                        self.p[k] = 1
                        mask -= bit
            for i, link in outputs[t]:
                source = self.sites[i][link.board][link.site]
                events[i][link.later][link.target] |= self.p[source] << link.port
            old = self.b
            self.tick()
            for log, tiles in zip(logs, self.sites):
                log.append(tuple(unpack(old, tile) ^ unpack(self.b, tile) for tile in tiles))
        if any(self.p):
            raise ValueError("undrained machine")
        return logs, [tuple(unpack(self.b, tile) for tile in tiles) for tiles in self.sites]


def main():
    histories = list(product(PAIRS, repeat=4))
    plane = Plane(len(histories))
    trace = [plane.frame([boot(*h[0]) for h in histories])]
    for j in range(1, 4):
        trace.append(plane.frame([observe(*h[j]) for h in histories]))

    # Score only after the last tick. The reference uses the previous reading,
    # without the circuit's warning bit or any of the simulator's decisions.
    totals = Counter()
    for i, history in enumerate(histories):
        a, b = history[0]
        q = p = last = a & b
        m = 0
        if trace[0][1][i] != (0, q, 0, word(q, 0)):
            raise ValueError("incorrect boot")
        for (a, b), (logs, fields) in zip(history[1:], trace[1:]):
            log, bits = logs[i], fields[i]
            e = a & b
            new = e if e == last else p
            commit = p ^ new
            taps = tuple(log[t][board] >> 1 for t, board in
                         ((1, H), (5, S), (8, H), (10, W), (12, W), (13, W)))
            if taps != (p, e, p ^ e, p ^ last, commit, new ^ e):
                raise ValueError("incorrect signals")
            m = (m-commit) % 4
            if (bits[S], bits[H] & 1, bits[W] & 1, bits[M]) != (0, new, new ^ e, word(q, m)):
                raise ValueError("incorrect state")
            touched = 0
            for t, row in enumerate(log):
                touched |= row[M]
                if t < 13 or not commit:
                    totals["locked"] += 1
                    if row[M]:
                        raise ValueError("changed a protected switch")
                totals["flips"] += pop(row[M])
                totals["outside"] += sum(map(pop, row[:M]))
            if touched != commit*4095:
                raise ValueError("incorrect protected visit mask")
            totals["commits"] += commit
            totals["holds"] += 1-commit
            p, last = new, e
    if totals != {"locked": 25428, "flips": 1980, "outside": 13155, "commits": 66, "holds": 702}:
        raise ValueError(totals)
    print(f"{len(histories)} histories; {totals['holds']} holds; {totals['commits']} repairs")
    print(f"{totals['locked']} protected rectangle-ticks, 0 flips; {totals['flips']} repair flips")
    print(f"{totals['outside']} changes outside the core during checks")
    print(f"{plane.ticks} full-plane ticks; {plane.size} bytes; SHA-256 {plane.digest.hexdigest()}")


if __name__ == "__main__":
    main()
