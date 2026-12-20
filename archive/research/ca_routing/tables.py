"""Compile arbitrary finite Boolean candidates into switching rectangles.

The truth tables are the model class, fixed when the encoder is built.
During an episode the external input consists only of single raw bit copies,
constant clock pulses, and the delayed label strobes. CPU construction.
"""

from dataclasses import dataclass

from fabric import Grid
from identify import compile_history
from learn import Program, Wire


@dataclass(frozen=True)
class Encoder:
    width: int
    count: int
    boards: tuple
    base: tuple
    links: tuple
    outputs: tuple
    pin: int

    def episode(self, history):
        """Reuse the same static circuits from one row to the next."""
        drives, copies, readouts = [], [], []
        for x, y in history:
            if not 0 <= x < 1 << self.width:
                raise ValueError("word too wide")
            start = len(drives)
            drives.extend(self.base)
            for i in range(self.width):
                if (x >> i) & 1:
                    for t in (0, 3):
                        drives[start+t] |= 1 << (self.pin+2*i)
            copies.extend(Wire(start+t, i, start+u, j) for t, i, u, j in self.links)
            # Feed the two identical samples required by the parity probe,
            # using just its first input position. A one-bit parity is identity.
            offset = len(drives)
            for i, (when, site) in enumerate(self.outputs):
                for t in (0, 6):
                    copies.append(Wire(start+when, site, offset+t, 5*i+3))
            row, [(tick, tap)], _ = compile_history(((0, y),), bank=(1,)*self.count)
            drives.extend(row.base)
            copies.extend(Wire(offset+t, i, offset+u, j) for t, i, u, j in row.links)
            readouts.append((offset+tick, tap))
        return Program(self.boards, tuple(drives), tuple(copies)).check(), readouts


def build(width, tables):
    """Table integer bit x gives the value on input x. Bit zero is handled first."""
    if width < 1 or not tables or any(t < 0 or t.bit_length() > 1 << width for t in tables):
        raise ValueError("invalid truth tables")
    # Duplicating a candidate preserves the OR and the set of consistent
    # functions. Pad to the next full binary tree for the readout.
    n = 1 << (len(tables)-1).bit_length()
    padded = (*tables, *([tables[-1]]*(n-len(tables))))
    leaves, _, _ = compile_history(((0, None),), bank=(1,)*n)
    boards = list(leaves.boards)
    pin = sum(g.size for g in boards)
    boards.extend([Grid(2, 1)]*width)
    events, links = [0]*(4+6*width), []
    for j in range(width):
        for t in (1, 2):
            events[t] |= 1 << (pin+2*j)
    # [x,1,1,x] at a horizontal switch provides x at tick 2 and !x at 3.
    next_site = pin+2*width

    def send(src, t, dst):
        if isinstance(src, int):  # a constant leaf, known before any episode
            events[t] |= src << dst
        else:
            links.append(Wire(*src, t, dst))

    def decision(table, depth, path):
        nonlocal next_site
        if depth == width:
            return (table >> path) & 1
        left = decision(table, depth+1, path)
        right = decision(table, depth+1, path | (1 << depth))
        j = next_site
        next_site += 8
        boards.extend((Grid(2, 1), Grid(2, 1), Grid(2, 2)))
        t = 4+6*(width-1-depth)
        for i, child in enumerate((left, right)):
            flag = (3-i, pin+2*depth+1)
            # [flag,child,child,flag] gives their conjunction at t+2.
            for k, src in enumerate((flag, child, child, flag)):
                send(src, t+k, j+2*i)
        for u in (t+3, t+4):
            send((t+2, j+1), u, j+6)
            send((t+2, j+3), u+1, j+5)
        return t+5, j+7

    outputs = tuple(decision(table, 0, 0) for table in padded)
    return Encoder(width, n, tuple(boards), tuple(events), tuple(links), outputs, pin)
