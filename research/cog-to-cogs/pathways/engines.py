"""Two interpreters for the same array: clock all sites, or contract restoring cells."""
from collections import defaultdict
from typing import NamedTuple

from circuit import OBS, READ, WIRING, calibration
from learn import simulate


def bit(word, i):
    return (word >> i) & 1


def read_bits(word, sites):
    data = word.to_bytes((max(sites)+8)//8, "little")
    return tuple(bit(data[i//8], i % 8) for i in sites)


def acquire(cut=False):
    """The unmodified archived simulator drives the entire sweep, starting blank."""
    program = calibration(cut)
    tr = simulate(program)
    assert tr[-1].bits & 511 == 0 and tr[-1].pending == 0
    for t, i, u, j in program.links:
        assert i == 8 and tr[u].bits >> j & 1 == tr[t].active >> i & 1
    return tr[-1].bits


class Clock:
    """Run a learn.Program with one bit per site, advancing every rectangle every tick."""
    def __init__(self, net):
        self.net = net
        self.size = (net.sites+7)//8
        self.fixed = [[] for _ in net.base]
        for t, i, later, j in net.links:
            self.fixed[later].append((t, i//8, 1 << (i % 8), j//8, 1 << (j % 8)))
        east = bytearray(self.size)
        north = defaultdict(lambda: bytearray(self.size))
        for start, g in net.frame().starts():
            for k in range(g.size):
                b, m = divmod(start+k, 8)
                if k % g.width < g.width-1:
                    east[b] |= 1 << m
                if k+g.width < g.size:
                    north[g.width][b] |= 1 << m
        self.east = int.from_bytes(east, "little")
        self.north = [(w, int.from_bytes(mask, "little")) for w, mask in north.items()]
        self.restore = 0
        for (kind, a, b), (t, i) in zip(net.gates, net.taps[net.offset:]):
            self.restore |= (7 << (i-3)) if kind == "|" else (1 << (i-1))

    def run(self, word, program):
        """Only the clock, the drives and the links are consulted during the run."""
        net = self.net
        assert word >> net.sites == 0 and not word & self.restore
        assert program.boards is net.boards and program.links[:len(net.links)] == net.links
        extra = defaultdict(list)
        for t, i, u, j in program.links[len(net.links):]:
            extra[u].append((t, i, j))
        history = []
        pending = 0
        for tick, base in enumerate(program.base):
            drives = bytearray(self.size)
            for t, i, m, j, n in self.fixed[tick]:
                if history[t][i] & m:
                    drives[j] |= n
            launch = base | int.from_bytes(drives, "little")
            for t, i, j in extra[tick]:
                launch |= bit(history[t][i//8], i % 8) << j
            assert not launch & pending
            active = pending | launch
            history.append(active.to_bytes(self.size, "little"))
            pending = (active & word & self.east) << 1
            for width, mask in self.north:
                pending |= (active & ~word & mask) << width
            word ^= active
        assert not pending and not word & self.restore and word >> net.sites == 0
        pins = tuple(bit(history[t][i//8], i % 8) for t, i in net.taps)
        return word, pins


class State(NamedTuple):
    grid: tuple       # Nine switch planes.
    registers: tuple  # Left switches of the response, possibility and target registers.


def initial(net, word):
    return State(read_bits(word & 511, range(9)),
                 read_bits(word & ((1 << (net.registers[-1]+1))-1), net.registers))


def tick(grid, pending, injected):
    """The nine-site rule, one independent experiment per bit of each integer."""
    new, out = [], [0]*9
    for i, (b, p, drive) in enumerate(zip(grid, pending, injected)):
        assert not p & drive
        a = p | drive
        if i < 6:
            out[i+3] |= a & ~b
        if i % 3 != 2:
            out[i+1] |= a & b
        new.append(b ^ a)
    return tuple(new), tuple(out), pending[8] | injected[8]


ZERO = (0,)*9


def boundary(blocks, width):
    """Compile the last three links per block before any input or measurement."""
    routes = [[0]*3 for _ in range(3)]
    full = (1 << width)-1
    for j, w in enumerate(blocks):
        for c, p in enumerate(WIRING[w]):
            routes[p][c] |= full << (j*width)
    return routes


def frame(net, state, high, routes, inputs, donor=None):
    """Contract only fixed restoring cells; no search, interpreter choices or state lookup."""
    grid, pending, seen = state.grid, ZERO, []
    for t, launch in enumerate(READ):
        grid, pending, tap = tick(grid, pending, tuple(high*bit(launch, i) for i in range(9)))
        if (t, 8) in OBS:
            seen.append(tap)
    assert pending == ZERO and grid == state.grid
    # Left switch of a read pair emits the old bit on the first of two probes.
    # Read-write pairs receive this same bit back to clear before their writes.
    v = [*state.registers, *seen, *(seen if donor is None else donor), *inputs, high]
    assert len(v) == net.offset
    for op, a, b in net.gates:
        if op == "&":
            v.append(v[a] & v[b])
        elif op == "|":
            v.append(v[a] | v[b])
        else:
            v.append(v[a] ^ v[b])
    new = list(state.registers)
    for dest, src in net.writes:
        new[dest] = v[src]
    launch = tuple((v[net.command[0]] & a) | (v[net.command[1]] & b) | (v[net.command[2]] & c)
                   for a, b, c in routes) + (0,)*6
    for t in range(len(net.base)-net.return_tick):
        grid, pending, _ = tick(grid, pending, launch if t == 0 else ZERO)
    assert pending == ZERO
    return State(grid, tuple(new)), v


def literal(net, word):
    """Consecutive tasks, no state writes between clocks. Compare every functional tap."""
    clock = Clock(net)
    cases, frames, checks = [], 0, 0
    for w in range(6):
        field, state = word, initial(net, word)
        routes = boundary([w], 1)
        sequence = []
        for goal, strobe in ((0, 1), (6, 2)):
            mode, moves, quiet = strobe, 0, 0
            while quiet < 2:
                label = goal if mode is not None else 0
                inputs = [bit(label, i) for i in range(4)] + [int(i == mode) for i in range(3)]
                clocks = net.frame(w, label, mode)
                field, pins = clock.run(field, clocks)
                state, v = frame(net, state, 1, routes, inputs)
                assert tuple(v) == pins and initial(net, field) == state
                assert not any(v[c] for c in net.command) or not quiet
                frames += 1
                checks += len(pins)
                moves += 1-v[net.hold]
                quiet += v[net.hold]
                mode = None
            sequence.append(dict(target=goal, changes=moves, final=field & 511,
                                 exact=not v[net.wrong], empty=bool(v[net.empty])))
        cases.append(sequence)
    return dict(frames=frames, tap_comparisons=checks, streams=cases)
