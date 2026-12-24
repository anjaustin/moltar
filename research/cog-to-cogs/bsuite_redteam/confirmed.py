"""Experimental circuits. One more pair per address remembers a rejection."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.extend(str(HERE.parent / name) for name in ("deep_sea", "memory_len"))
from chain_switches import Circuit, Clock, frame
from shoal import Fabric, Layout, Pairs, PAIR, Program, Wire, timings


def chain_frame(cue=0, reward=None):
    old = frame("cut", cue, reward)
    links = list(old.links)
    for tap, reply, c in ((1, 6, 8), (3, 5, 10)):
        # Probe on loss. The first east pulse confirms; the second sets
        # a new tentative rejection after the addressed terminal clear.
        links.extend((Wire(8, tap, 9, c), Wire(8, tap, 10, c),
                      Wire(10, c+1, 11, reply), Wire(11, c+1, 16, c),
                      Wire(11, tap, 12, c), Wire(11, tap, 13, c),
                      Wire(13, c+1, 15, c)))
    return Program(old.boards+(PAIR, PAIR), old.base+(0, 0, 0), tuple(links)).check()


class Chain(Circuit):
    def __init__(self):
        self.bits = 0
        self.inputs = {cue: Clock(chain_frame(cue)) for cue in (-1, 0, 1)}
        self.feedback = {r: Clock(chain_frame(reward=r)) for r in (-1, 1)}


class SeaLayout(Layout):
    """Reuse the original two trees, action inputs, P strobes and broadcast."""
    def __init__(self, n):
        super().__init__(n, "linked")
        _, w, _ = timings(n)
        links = [wire for wire in self.links if wire.tick < w]
        self.boards += (PAIR,)*self.count
        self.fixed.append(0)
        self.ticks += 1
        for j in range(self.count):
            a, d, p, c = 6*j, 6*j+2, 6*j+4, self.sites+2*j
            links.extend((Wire(w+1, p+1, w+2, c), Wire(w+1, p+1, w+3, c),
                          Wire(w+3, c+1, w+4, d), Wire(w+3, c+1, w+5, d),
                          Wire(w+4, c+1, w+9, c), Wire(w+4, p+1, w+5, c),
                          Wire(w+4, p+1, w+6, c), Wire(w+6, c+1, w+8, c),
                          Wire(w+4, p+1, w+6, p), Wire(w+6, d+1, w+7, a),
                          Wire(w+8, a+1, w+9, d)))
        self.sites += 2*self.count
        self.links = tuple(links)

    def inventory(self):
        result = super().inventory()
        result["or_cells"] -= self.count
        return result


class Sea(Fabric):
    def __init__(self, n):
        super().__init__(n, "linked")
        self.tentative = Pairs()

    def clock(self, observation, flags, cut=False):
        a, d, p, c = self.button, self.closed, self.pending, self.tentative
        action = int(bool(a.drive(observation)))
        a.drive(observation)
        report = int(bool(d.drive(observation)))
        d.drive(observation)
        reply = (report & (1-int(cut))) | (flags & 1)
        signal = -reply & self.full
        selected = p.drive(signal)           # w
        p.drive(signal)
        confirm = c.drive(selected)          # w+2
        remember = c.drive(selected)
        old = p.drive(self.full)             # w+3
        p.drive(self.full)
        d.drive(confirm)                     # w+4
        change = d.drive(confirm)
        clear = c.drive(old)                 # w+5
        c.drive(old)
        p.drive(old)                         # w+6
        close = a.drive(change)              # w+7
        c.drive(clear)                       # w+8
        d.drive(close)                       # w+9
        c.drive(remember)
        p.drive(observation)
        return (action | report << 1 | reply << 2 |
                int(bool(change)) << 3 | int(bool(close)) << 4)
