"""Deep Sea circuit: a button, a closed flag and a pending choice per pixel."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "archive/research/ca_routing"))
from learn import Grid, Program, Wire

MODES = ("linked", "isolated", "swapped", "alternating", "cost")
PIN = dict(linked=0, isolated=0, swapped=0, alternating=1, cost=2)
PAIR, OR, INPUT = Grid(2, 1), Grid(2, 2), Grid(1, 1)


def pins(reward, terminal):
    """Three binary transducers. The wiring selects one at construction."""
    if reward is None:
        return 0
    return int(terminal and reward <= 0) | (int(reward <= 0) << 1) | (int(reward == 0) << 2)


def timings(size):
    depth = (size*size).bit_length()
    broadcast = 2 + 3*depth
    return 1 << depth, broadcast, broadcast+10


def disjunction(links, left, right, base):
    """Drive northwest twice and southeast twice. The two arrivals coincide."""
    t = left[0] + 1
    assert right[0] == t-1
    for (_, src), start, dest in ((left, t, base+2), (right, t+1, base+1)):
        if src is not None:
            links.extend(Wire(t-1, src, u, dest) for u in (start, start+1))
    return t+2, base+3


class Layout:
    """Full, static learn.Program wiring, including both trees and broadcast."""
    def __init__(self, size, mode):
        self.mode = mode
        self.count = n = size*size
        if mode not in MODES or size < 2 or (mode == "swapped" and size % 2):
            raise ValueError("bad layout")
        k, w, self.ticks = timings(size)
        self.boards = (PAIR,)*(3*n) + (INPUT,)*3 + (OR,)*(2*k-2)
        self.sites = 6*n + 3 + 8*(k-1)
        self.links = []
        root = 6*n + 3

        def tree(leaves):
            nonlocal root
            layer = [(1, src) for src in leaves + [None]*(k-len(leaves))]
            while len(layer) > 1:
                upper = []
                for a, b in zip(layer[::2], layer[1::2]):
                    upper.append(disjunction(self.links, a, b, root))
                    root += 4
                layer = upper
            return layer[0]

        self.action = tree([6*j+1 for j in range(n)])
        reports = [6*j+3 for j in range(n)] if mode in ("linked", "swapped") else []
        self.reply = tree(reports + [6*n + PIN[mode]])
        assert self.reply[0] == self.action[0] == w-1 and root == self.sites
        self.fixed = [0]*self.ticks
        for a in range(0, 6*n, 6):
            d, p = a+2, a+4
            # Probe the pending switch with the broadcast; the first east
            # arrival means this pixel must evaluate the incoming evidence.
            self.links.extend((Wire(*self.reply, w, p), Wire(*self.reply, w+1, p),
                               Wire(w+1, p+1, w+2, d), Wire(w+1, p+1, w+3, d),
                               Wire(w+4, d+1, w+5, a), Wire(w+4, p+1, w+6, p)))
            if mode != "alternating":
                self.links.append(Wire(w+6, a+1, w+7, d))
            self.fixed[w+3] |= 1 << p
            self.fixed[w+4] |= 1 << p
        self.links = tuple(self.links)

    def frame(self, pixel, flags):
        drives = self.fixed.copy()
        drives[1] |= flags << (6*self.count)
        if pixel is not None:
            assert 0 <= pixel < self.count
            other = pixel ^ int(self.mode == "swapped")
            observation = (1 << (6*pixel)) | (1 << (6*other+2))
            drives[0] |= observation
            drives[1] |= observation
            drives[-2] |= 1 << (6*pixel+4)
        return Program(self.boards, tuple(drives), self.links)

    def inventory(self):
        self.frame(0, 7).check()
        return dict(specialists=self.count, sites=self.sites, ticks=self.ticks,
                    copies=len(self.links), or_cells=len(self.boards)-3*self.count-3,
                    output_tick=self.action[0], max_delay=max(u-t for t, _, u, _ in self.links))


class Pairs:
    """One bit per location. Right sites have no internal successors."""
    __slots__ = ("left", "right")

    def __init__(self):
        self.left = self.right = 0

    def drive(self, mask):
        """Left sites switch on arrival. East-going pulses reach taps one tick later."""
        east = self.left & mask
        self.left ^= mask
        self.right ^= east
        return east


class Fabric:
    """Packed evaluation of Layout. OR trees reduce pulse planes to one pulse."""
    def __init__(self, size, mode):
        if mode not in MODES or size < 2 or (mode == "swapped" and size % 2):
            raise ValueError("bad fabric")
        self.full = (1 << (size*size)) - 1
        self.even = self.full//3
        self.swap = mode == "swapped"
        self.return_link = int(mode in ("linked", "swapped"))
        self.close_link = -int(mode != "alternating")
        self.pin = PIN[mode]
        self.button, self.closed, self.pending = Pairs(), Pairs(), Pairs()

    def clock(self, observation, flags, cut=False):
        """Action pulse in bit 0; bits 1–4 are write-only audit taps."""
        a, d, p = self.button, self.closed, self.pending
        query = observation
        if self.swap:
            query = ((query & self.even) << 1) | ((query >> 1) & self.even)
        action = int(bool(a.drive(observation)))        # t=0, OR first arrivals
        a.drive(observation)                           # t=1
        report = int(bool(d.drive(query)))              # t=0
        d.drive(query)                                 # t=1
        reply = (report & self.return_link & (1-int(cut))) | ((flags >> self.pin) & 1)
        signal = -reply & self.full                    # broadcast fixed copies
        selected = p.drive(signal)                     # w
        p.drive(signal)                                # w+1
        d.drive(selected)                              # w+2
        change = d.drive(selected)                     # w+3, second east = still open
        old = p.drive(self.full)                       # w+3
        p.drive(self.full)                             # w+4
        close = a.drive(change) & self.close_link      # w+5
        p.drive(old)                                   # w+6
        d.drive(close)                                 # w+7
        p.drive(observation)                           # w+8
        return (action | (report << 1) | (reply << 2) |
                (int(bool(change)) << 3) | (int(bool(close)) << 4))
