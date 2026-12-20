"""Continuous feedback through the offline AIE arithmetic model. No device calls."""

import hashlib
from itertools import islice, product

from model_replay import FILTERS, MIX, expected_maps, locations, net, unpack
from test_prior import GRID, PAIRS, PREDICT, SETUP, TAIL, assessment, pair, word


class Plane:
    """Keep model output across ticks and frames, starting with both planes blank."""

    def __init__(self, count):
        self.sites = list(islice(locations(GRID), count))
        if len(self.sites) != count:
            raise ValueError("batch does not fit")
        self.p = bytearray(net.N)
        self.b = bytearray(net.N)
        self.keep = {k for tile in self.sites for k in tile}
        self.digest = hashlib.sha256()
        self.ticks = self.nbytes = 0

    def tick(self):
        maps = net.reference(self.p + self.b, MIX, FILTERS)
        for name, expected in expected_maps(self.p, self.b).items():
            if maps[name] != expected:
                raise ValueError(f"{name} differs at tick {self.ticks}")
            self.digest.update(maps[name])
            self.nbytes += len(maps[name])
        self.p = bytearray(maps["loop66"][::16])
        self.b = bytearray(maps["loop66"][1::16])
        # A one-site gap catches pulses that have left an open edge.
        for k, signal in enumerate(self.p):
            if signal and k not in self.keep:
                self.p[k] = 0
        self.ticks += 1

    def drive(self, frames):
        if len(frames) != len(self.sites) or any(self.p):
            raise ValueError("wrong batch size or pending pulses")
        ticks = len(frames[0].inputs)
        if any(f.grid != GRID or len(f.inputs) != ticks for f in frames):
            raise ValueError("unaligned frames")
        before = [unpack(self.b, tile) for tile in self.sites]
        answers = [0]*len(frames)
        for t in range(ticks):
            for i, (f, tile) in enumerate(zip(frames, self.sites)):
                mask = f.inputs[t]
                while mask:
                    bit = mask & -mask
                    k = tile[bit.bit_length()-1]
                    if self.p[k]:
                        raise ValueError("occupied injection")
                    self.p[k] = 1
                    mask -= bit
                for j, (tick, site) in enumerate(f.probes):
                    if tick == t:
                        answers[i] |= self.p[tile[site]] << j
            self.tick()
        # The simulator checks the observed taps and endpoints; it supplies
        # neither next-tick state nor the bit that selects a feedback tail.
        for i, (f, tile) in enumerate(zip(frames, self.sites)):
            ref = f.run(before[i])
            if (answers[i], unpack(self.b, tile), unpack(self.p, tile)) != (ref.answer, ref.state, 0):
                raise ValueError(f"simulator disagrees in tile {i} at tick {self.ticks}")
        return answers


def main():
    histories = list(product(PAIRS, repeat=4))
    live = len(histories)
    # Controls replay the 16 repeated-input histories, substituting only the
    # reference-disagreement tap (bit 2) for the actual error tap (bit 3).
    histories.extend((boot, x, x, x) for boot, x in product(PAIRS, repeat=2))
    n = len(histories)
    plane = Plane(n)
    plane.drive([SETUP]*n)
    enrolled = plane.drive([pair(*h[0], "enroll") for h in histories])
    observations = []
    for j in range(1, 4):
        observed = plane.drive([assessment(h[j]) for h in histories])
        tails = [TAIL[(answer >> (3 if i < live else 2)) & 1] for i, answer in enumerate(observed)]
        plane.drive(tails)
        observations.append(observed)
    final = plane.drive([PREDICT]*n)

    # Score only after all launches. Check each reading, disagreement, forecast,
    # error, and the full final field against the algebraic specification.
    repeated = [[0]*4 for _ in range(2)]
    writes = [0, 0]
    for i, history in enumerate(histories):
        q, *values = [a & b for a, b in history]
        if enrolled[i] != q:
            raise ValueError("incorrect enrollment")
        control = int(i >= live)
        m = 0
        for j, e in enumerate(values):
            p, d = q ^ (m & 1), q ^ e
            error = p ^ e
            if observations[j][i] != p + 2*e + 4*d + 8*error:
                raise ValueError(f"wrong observation in tile {i}, pair {j+1}")
            change = d if control else error
            m = (m-change) % 4
            writes[control] += change
            if history[1] == history[2] == history[3]:
                repeated[control][j] += error
        if history[1] == history[2] == history[3]:
            repeated[control][3] += final[i] ^ values[-1]
        if final[i] != q ^ (m & 1) or unpack(plane.b, plane.sites[i]) != word(q, m):
            raise ValueError(f"wrong final forecast or field in tile {i}")
    if (repeated, writes) != ([[6, 0, 0, 0], [6, 0, 6, 0]], [288, 18]):
        raise ValueError("feedback controls changed")
    print(f"{live} live histories, {n-live} controls; writes {writes}")
    print(f"Repeated-pair errors /16 (error vs reference): {repeated}")
    print(f"{plane.ticks} full-plane ticks; {plane.nbytes} bytes; SHA-256 {plane.digest.hexdigest()}")


if __name__ == "__main__":
    main()
