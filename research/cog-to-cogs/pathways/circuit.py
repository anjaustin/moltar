"""Fixed switching rectangles and copies. No response, distance or decision tables."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "archive/research/ca_routing"))
from fabric import Grid, gate
from learn import Program, Wire

G = Grid(3, 3)
PAIR = Grid(2, 1)
OR_BOARD = Grid(2, 2)
READ = tuple(x for b in range(2) for a in range(2) for x in gate(a, b).inputs)
OBS = tuple((12*i+6, 8) for i in range(4))
WIRING = tuple(permutations(range(3)))
SLOTS = range(256)
MAP_BITS = 4*len(SLOTS)
DEPTH = 13  # Previous maximum distance with known coordinates.


def shift(q, port):
    """Next count coordinate. Two port-2 pulses equal eight at 0 and four at 1."""
    i, j, k = q % 16, (q//16) % 8, q//128
    if port == 0:
        i += 1
    elif port == 1:
        j += 1
    else:
        assert port == 2
        k += 1
        if k == 2:
            i, j, k = i+8, j+4, 0
    return i % 16 + 16*(j % 8) + 128*k


def calibration(cut=False):
    """One fixed input history. Only site 8 of the actual grid writes response memory."""
    base, links = [], []

    def pulse(port):
        base.extend((1 << port, 0, 0, 0, 0))

    for q in SLOTS:
        for x, (t, site) in enumerate(OBS):
            time = len(base) + t
            if not cut:
                links.append(Wire(time, site, time+1, 9+2*(4*q+x)))
        base.extend(READ)
        pulse(0)
        if q % 16 == 15:
            pulse(1)
        if q % 128 == 127:
            pulse(2)
    for p in (0,)*8 + (1,)*12:
        pulse(p)
    # Unused controller boards are quiet throughout this prefix.
    return Program((G,) + (PAIR,)*MAP_BITS, tuple(base), tuple(links)).check()


class Net:
    """Allocate a fixed gate array. A pin denotes a (tick, site) pulse, never its value."""
    def __init__(self):
        self.boards, self.base, self.links = [G], list(READ), []
        self.sites = 9
        self.taps, self.gates, self.registers = [], [], []
        self.writes = []
        self.map = [self.register(True) for _ in range(MAP_BITS)]
        self.old = [[self.register() for q in SLOTS] for w in WIRING]
        self.saved = [self.register() for x in OBS]
        self.actual = [self.pin(t, i) for t, i in OBS]
        self.sense = []
        self.evidence_links = []
        for a in self.actual:
            t = self.taps[a][0]+1
            i = self.board(Grid(1, 1))
            self.sense.append(self.pin(t, i))
            self.evidence_links.append(Wire(*self.taps[a], t, i))
        self.inputs = [self.pin(len(READ), self.board(Grid(1, 1))) for _ in range(7)]
        self.one = self.pin(0, self.board(Grid(1, 1)))
        self.drive(0, self.taps[self.one][1])
        self.offset = len(self.taps)
        self.build()
        self.finish()

    def board(self, g):
        start = self.sites
        self.sites += g.size
        self.boards.append(g)
        return start

    def pin(self, t, i):
        self.taps.append((t, i))
        return len(self.taps)-1

    def drive(self, t, i):
        while len(self.base) <= t:
            self.base.append(0)
        self.base[t] |= 1 << i

    def register(self, readonly=False):
        i = self.board(PAIR)
        self.registers.append(i)
        self.drive(0, i)
        self.drive(1, i)
        if not readonly:
            self.links.append(Wire(1, i+1, 3, i))  # Return old ones to clear.
        return self.pin(1, i+1)

    def cell(self, kind, a, b):
        """Two restoring pair schedules and a restoring two-input collision."""
        u, v = self.taps[a], self.taps[b]
        t = max(u[0], v[0])+1
        i = self.board(OR_BOARD if kind == "|" else PAIR)
        self.gates.append((kind, a, b))
        if kind == "|":
            self.links.extend((Wire(*u, t, i+2), Wire(*u, t+1, i+2),
                               Wire(*v, t+1, i+1), Wire(*v, t+2, i+1)))
            return self.pin(t+2, i+3)
        # First east departure at the second drive gives AND. Two extra
        # strobes in the middle expose XOR. Both versions restore the left.
        extra = 2 if kind == "^" else 0
        if extra:
            self.drive(t+2, i)
            self.drive(t+3, i)
        self.links.extend((Wire(*u, t, i), Wire(*v, t+1, i),
                           Wire(*v, t+2+extra, i), Wire(*u, t+3+extra, i)))
        return self.pin(t+2+extra//2, i+1)

    def both(self, a, b):
        return self.cell("&", a, b)

    def invert(self, a):
        return self.cell("^", a, self.one)

    def either(self, a, b):
        return self.cell("|", a, b)

    def any(self, signals):
        row = list(signals)
        while len(row) > 1:
            row = [self.either(a, b) for a, b in zip(row[::2], row[1::2])] + (
                row[-1:] if len(row) % 2 else [])
        return row[0]

    def different(self, left, right):
        assert len(left) == len(right) == 4
        return self.any(self.cell("^", a, b) for a, b in zip(left, right))

    def build(self):
        known, hidden, transfer = self.inputs[4:]
        opening = self.any((known, hidden, transfer))
        repeat = self.invert(opening)
        goal = [self.either(self.both(opening, x), self.both(repeat, y))
                for x, y in zip(self.inputs, self.saved)]
        self.writes.extend(zip(self.saved, goal))
        self.wrong = self.different(self.actual, goal)
        run = self.both(self.wrong, self.different(self.sense, goal))

        records = [self.map[4*q:4*q+4] for q in SLOTS]
        match = [self.invert(self.different(row, self.sense)) for row in records]
        wave = [self.invert(self.different(row, goal)) for row in records]
        self.live = []
        for w, old in enumerate(self.old):
            seed = self.either(hidden, self.both(transfer, self.any(old)))
            if w == 0:
                seed = self.either(known, seed)
            self.live.append([self.both(m, self.either(seed, self.both(repeat, prev)))
                              for m, prev in zip(match, old)])
        self.possible = [self.any(row) for row in self.live]
        self.empty = self.invert(self.any(self.possible))
        occupied = [self.any(column) for column in zip(*self.live)]

        # At radius r the pulse at q says that some r-step continuation
        # reaches the target. Select the predecessor wave of the first hit.
        layers, self.first = [], []
        available = run
        for _ in range(DEPTH):
            layers.append(wave)
            wave = [self.any(wave[shift(q, p)] for p in range(3)) for q in SLOTS]
            hit = self.any(self.both(a, b) for a, b in zip(occupied, wave))
            self.first.append(self.both(available, hit))
            available = self.both(available, self.invert(hit))
        close = [self.any(self.both(flag, row[q]) for flag, row in zip(self.first, layers))
                 for q in SLOTS]
        self.command = []
        for c in range(3):
            wanted = self.any(self.both(row[q], close[shift(q, perm[c])])
                              for row, perm in zip(self.live, WIRING) for q in SLOTS)
            self.command.append(self.both(wanted, self.invert(self.any(self.command)))
                                if self.command else wanted)
        self.hold = self.invert(self.any(self.command))
        # The same command pulse reaches the real wire and the predicted
        # successor of every surviving possibility. No address decoder outside.
        for perm, prev, row in zip(WIRING, self.old, self.live):
            incoming = [[self.both(self.hold, bit)] for bit in row]
            for c, action in enumerate(self.command):
                for q in SLOTS:
                    incoming[shift(q, perm[c])].append(self.both(action, row[q]))
            self.writes.extend((dest, self.any(arrivals)) for dest, arrivals in zip(prev, incoming))

    def finish(self):
        assert len(self.gates)+self.offset == len(self.taps)
        assert sorted(i for i, _ in self.writes) == list(range(MAP_BITS, len(self.registers)))
        assert self.registers == list(range(9, 9+2*(1024+1536+4), 2))
        self.return_tick = max(t for t, _ in self.taps)+4
        self.base.extend([0]*(self.return_tick+5-len(self.base)))
        for dest, signal in self.writes:
            self.links.append(Wire(*self.taps[signal], self.return_tick, self.registers[dest]))
        self.boards, self.base, self.links = tuple(self.boards), tuple(self.base), tuple(self.links)
        assert self.sites <= 300000 and len(self.links)+7 <= 500000 and len(self.base) <= 512

    def frame(self, wiring=0, label=0, mode=None, donor=None):
        """Physical links differ only at the final boundary. No data choose a link."""
        drives = list(self.base)
        for pin in self.inputs[:4]:
            drives[len(READ)] |= (label & 1) << self.taps[pin][1]
            label >>= 1
        if mode is not None:
            drives[len(READ)] |= 1 << self.taps[self.inputs[4+mode]][1]
        extra = list(self.evidence_links)
        if donor is not None:
            for x, (_, _, t, i) in enumerate(extra):
                drives[t] |= ((donor >> x) & 1) << i
            extra = []
        extra.extend(Wire(*self.taps[a], self.return_tick, p)
                     for a, p in zip(self.command, WIRING[wiring]))
        return Program(self.boards, tuple(drives), self.links+tuple(extra))

    def inventory(self):
        p = self.frame()
        prefix = calibration()
        delta = [0]*len(p.base)
        for t, _, later, _ in p.links:
            delta[t] += 1
            delta[later] -= 1
        active = peak = 0
        for change in delta:
            active += change
            peak = max(peak, active)
        assert active == 0
        return dict(sites=self.sites, registers=len(self.registers), target=4, grid=9,
                    predictions=1536, responses=MAP_BITS, boards=len(self.boards),
                    restoring_gates=Counter(kind for kind, a, b in self.gates),
                    taps=len(self.taps), response_ticks=[t for t, _ in OBS],
                    label_tick=len(READ), command_ticks=[self.taps[i][0] for i in self.command],
                    return_tick=self.return_tick, ticks=len(self.base), copies=len(p.links),
                    neighbor_edges=sum(2*g.size-g.width-g.height for g in p.boards),
                    peak_copy_slots=peak, separate_delay_bits=sum(b-a for a, _, b, _ in p.links),
                    distinct_directed_pairs=len({(i, j) for _, i, _, j in p.links}),
                    longest_copy_delay=max(b-a for a, _, b, _ in p.links),
                    calibration_ticks=len(prefix.base), calibration_copies=len(prefix.links),
                    calibration_probes=MAP_BITS, calibration_changes=(len(prefix.base)-256*len(READ))//5)
