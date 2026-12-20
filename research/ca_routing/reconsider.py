"""Four open grids joined by fixed, clocked copies of individual occupancy bits.

The links are additional wiring. Each samples before departure and drives a
boundary site at a specified later tick. No switch or answer selects a link.
"""

from dataclasses import dataclass
from typing import NamedTuple

from fabric import Grid
from test_prior import GRID, PREDICT, SETUP, TAIL, chained, pair

S, H, W, M = range(4)  # sensor, working prediction, warning, protected machine
BOARDS = (Grid(1, 2), Grid(2, 1), Grid(2, 1), GRID)
EMPTY = (0, 0, 0, 0)
PORTS = tuple(sum(1 << site for site in set(g.ports)) for g in BOARDS)
ISSUE = chained(TAIL[1], PREDICT)


class Link(NamedTuple):
    tick: int
    board: int
    site: int
    later: int
    target: int
    port: int


LINKS = (
    # The second north departure of the sensor arrives at 5, 7 or 9.
    *(Link(t, S, 1, t+1, H, 0) for t in (5, 7, 9)),
    # Two copies of the disagreement. W separates them by its old orientation.
    Link(8, H, 1, 11, W, 0), Link(8, H, 1, 12, W, 0),
    # Clear the old warning, then apply the new warning.
    Link(10, W, 1, 13, W, 0), Link(13, W, 1, 14, W, 0),
    # On confirmation, read H twice, then use the first east departure to clear it.
    Link(12, W, 1, 13, H, 0), Link(12, W, 1, 14, H, 0),
    Link(14, H, 1, 15, H, 0),
    # Copies of that same confirmation drive the eleven launches of ISSUE.
    *(Link(12, W, 1, 13+t, M, j) for t, mask in enumerate(ISSUE.inputs)
      for j in range(GRID.size) if mask & (1 << j)),
    # Refill H from the actual issued forecast, including when it is zero.
    Link(26, M, 11, 27, H, 0),
)


@dataclass(frozen=True)
class Plan:
    base: tuple
    links: tuple

    def drive(self, t, activity):
        u = list(self.base[t])
        for link in self.links[t]:
            bit = (activity[link.tick][link.board] >> link.site) & 1
            u[link.target] |= bit << link.port
        return tuple(u)


def plan(base, links):
    slots = [[] for _ in base]
    used = [list(row) for row in base]
    for row in base:
        if len(row) != len(BOARDS) or any(mask & ~ports for mask, ports in zip(row, PORTS)):
            raise ValueError("invalid input ports")
    for link in links:
        t, board, site, later, target, port = link
        if not (0 <= board < len(BOARDS) and 0 <= target < len(BOARDS)):
            raise ValueError("invalid board")
        if not (0 <= t < later < len(base) and 0 <= site < BOARDS[board].size):
            raise ValueError("invalid link timing or source")
        if port not in BOARDS[target].ports or used[later][target] & (1 << port):
            raise ValueError("occupied or nonboundary port")
        used[later][target] |= 1 << port
        slots[later].append(link)
    return Plan(tuple(base), tuple(tuple(row) for row in slots))


def boot(a, b):
    if a not in (0, 1) or b not in (0, 1):
        raise ValueError("expected two bits")
    f = chained(SETUP, pair(a, b, "enroll"), PREDICT)
    return plan([(0, 0, 0, mask) for mask in f.inputs], (Link(87, M, 11, 88, H, 0),))


def observe(a, b, links=LINKS):
    if a not in (0, 1) or b not in (0, 1):
        raise ValueError("expected two bits")
    sensor = (2, 3 if a else 6, 4 if b else 8, 9)
    base = [(int(t in sensor), int(t in (0, 1, 7)), int(t in (9, 10)), 0) for t in range(35)]
    return plan(base, links)


@dataclass(frozen=True)
class Run:
    final: tuple
    drives: tuple
    activity: tuple

    def samples(self):
        """Diagnostics only: forecast, evidence, mismatch, old warning, commit, new warning."""
        return tuple(self.activity[t][board] >> 1 for t, board in
                     ((1, H), (5, S), (8, H), (10, W), (12, W), (13, W)))


def run(program, start=EMPTY):
    if len(start) != len(BOARDS) or any(x & ~g.full for x, g in zip(start, BOARDS)):
        raise ValueError("invalid switch field")
    bits, pending = list(start), [0]*len(BOARDS)
    drives, activity = [], []
    for t in range(len(program.base)):
        u = program.drive(t, activity)
        drives.append(u)
        now = tuple(x | y for x, y in zip(pending, u))
        activity.append(now)
        for j, (g, a) in enumerate(zip(BOARDS, now)):
            if pending[j] & u[j]:
                raise ValueError(f"occupied injection at tick {t} on board {j}")
            east, north = g.edges
            pending[j] = ((a & bits[j] & east) << 1) | ((a & ~bits[j] & north) << g.width)
            bits[j] ^= a
    if any(pending):
        raise ValueError("incomplete frame")
    return Run(tuple(bits), tuple(drives), tuple(activity))
