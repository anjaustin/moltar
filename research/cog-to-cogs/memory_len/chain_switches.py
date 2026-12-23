"""Two cue switches address two reply switches. The only output is a pulse."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "archive/research/ca_routing"))
from learn import Grid, Program, Wire, simulate

BOARDS = (Grid(2, 1), Grid(2, 1), Grid(2, 2))
MODES = ("learn", "cut", "given", "erase")
TICKS = 15
TAP = (7, 7)
PRIME = Program(BOARDS, (1 << 5, 0), ()).check()


def frame(mode, cue=0, reward=None):
    """One schedule. Input pins: negative sign, positive sign, loss, end."""
    if mode not in MODES or cue not in (-1, 0, 1):
        raise ValueError("invalid arm or cue")
    if reward is not None and (reward not in (-1, 1) or cue):
        raise ValueError("feedback requires an empty cue and a terminal reward")
    base = [0] * TICKS
    base[0] = {-1: 1, 0: 0, 1: 4}[cue]
    base[3] = base[4] = 5  # Read both cues and restore them.
    if reward == -1:
        base[7] = base[8] = 5
    if reward is not None or mode == "erase":
        base[10] = base[11] = 5

    links = []
    for left, reply, start in ((0, 6, 6), (2, 5, 5)):
        # Seeing the same cue again must leave its switch set.
        links.append(Wire(1, left+1, 2, left))
        # Read the selected reply twice. Its 1 arrives at the common
        # northeast site on tick 7, from the west or from the south.
        links.extend(Wire(4, left+1, t, reply) for t in (start, start+1))
        if mode == "learn":
            links.append(Wire(8, left+1, 9, reply))  # Addressed loss.
        links.append(Wire(11, left+1, 13, left))    # Addressed clear.
    return Program(BOARDS, tuple(base), tuple(links)).check()


class Clock:
    """Execute all ticks with packed sites. No state or action lookup."""
    def __init__(self, program):
        self.east = self.north = 0
        for offset, grid in program.starts():
            assert grid.width == 2
            east, north = grid.edges
            self.east |= east << offset
            self.north |= north << offset
        incoming = [[] for _ in program.base]
        for tick, site, later, dest in program.links:
            incoming[later].append((tick, 1 << site, 1 << dest))
        self.schedule = tuple(zip(program.base, incoming))

    def run(self, bits):
        arrivals = []
        pending = 0
        for drive, wires in self.schedule:
            for tick, source, dest in wires:
                if arrivals[tick] & source:
                    drive |= dest
            assert not drive & pending
            active = drive | pending
            arrivals.append(active)
            pending = ((active & bits & self.east) << 1) | ((active & ~bits & self.north) << 2)
            bits ^= active
        assert not pending
        tick, site = TAP
        return bits, (arrivals[tick] >> site) & 1


class Circuit:
    """The eight orientations are the only state carried between frames."""
    def __init__(self, mode):
        self.inputs = {c: Clock(frame(mode, cue=c)) for c in (-1, 0, 1)}
        self.feedback = {r: Clock(frame(mode, reward=r)) for r in (-1, 1)}
        self.bits = simulate(PRIME)[-1].bits if mode in ("given", "erase") else 0

    def choose(self, cue):
        self.bits, pulse = self.inputs[cue].run(self.bits)
        return pulse

    def finish(self, reward):
        self.bits, _ = self.feedback[reward].run(self.bits)
