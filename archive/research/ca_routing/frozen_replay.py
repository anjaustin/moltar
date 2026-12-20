"""Replay locked and authorized schedules in the offline AIE arithmetic model."""

import hashlib
from itertools import islice, product

from fabric import Frame
from frozen import CORE, GRID, REPAIR, Frozen, enroll, sense
from model_replay import batch, locations, unpack
from test_frozen import join
from test_prior import PAIRS

IDLE = Frame(GRID, (0,)*len(REPAIR.inputs), ())


def schedule(history, grants):
    """Record branch choices for replay. Pad skipped repairs for batching."""
    boot, *rest = history
    state = Frozen.start(*boot)
    parts, wakes = [enroll(*boot)], []
    for inputs, grant in zip(rest, grants):
        e, new = state.check(*inputs, repair=grant)
        wake = grant and state.forecast != e
        parts.extend((sense(*inputs), REPAIR if wake else IDLE))
        wakes.append(wake)
        state = new
    return join(*parts), wakes


class Audit:
    """Inspect every output switch, including within a supposedly frozen frame."""

    def __init__(self, tiles, wakes):
        self.tiles = tiles
        self.wakes = wakes
        self.last = [0]*len(tiles)
        self.digest = hashlib.sha256()
        self.maps = self.size = self.protected = self.flips = 0

    def update(self, data):
        self.digest.update(data)
        self.size += len(data)
        self.maps += 1
        # batch supplies maps 64, 65, 66 in that order. Switches are channel 1 of 66.
        if self.maps % 3:
            return
        t = self.maps//3 - 1
        bits = data[1::16]
        for i, tile in enumerate(self.tiles):
            current = unpack(bits, tile)
            changed = (current ^ self.last[i]) & CORE
            self.last[i] = current
            if t < 96:
                continue
            step, offset = divmod(t-96, 30)
            if offset < 8 or not self.wakes[i][step]:
                self.protected += 1
                if changed:
                    raise ValueError(f"locked switch changed in tile {i}, tick {t}")
            else:
                self.flips += sum((changed >> j) & 1 for j in range(GRID.size))


def main():
    # Authorize the first check, then lock. On 16 alternating histories also
    # test zero permissions and permission on all three checks.
    cases = [(history, (True, False, False)) for history in product(PAIRS, repeat=4)]
    cases.extend(((a, b, a, b), (grant,)*3) for grant in (False, True)
                 for a, b in product(PAIRS, repeat=2))
    frames, wakes = zip(*(schedule(*case) for case in cases))
    tiles = list(islice(locations(GRID), len(cases)))
    if len(tiles) != len(cases):
        raise ValueError("batch does not fit")
    audit = Audit(tiles, wakes)
    ticks, answers = batch([(f, 0) for f in frames], tiles, audit)
    # Check independently that every scheduled repair is exactly the one the
    # model's own issued forecast and reading would select.
    for ((history, grants), decisions, answer) in zip(cases, wakes, answers):
        p, answer = answer & 1, answer >> 1
        if p != history[0][0] & history[0][1]:
            raise ValueError("bad initial forecast")
        for (a, b), grant, wake in zip(history[1:], grants, decisions):
            e, answer = answer & 1, answer >> 1
            if e != a & b or wake != (grant and p != e):
                raise ValueError("wrong evidence or wake decision")
            if wake:
                p, answer = answer & 1, answer >> 1
                if p != e:
                    raise ValueError("bad repaired forecast")
    counts = [sum(map(sum, group)) for group in (wakes[:256], wakes[256:272], wakes[272:])]
    if (counts, ticks, audit.protected, audit.flips) != ([96, 0, 18], 186, 23412, 3426):
        raise ValueError("unexpected activity totals")
    print(f"{len(cases)} histories; repairs {counts}; {audit.protected} locked tile-ticks with 0 core flips")
    print(f"{audit.flips} core flips during repairs; {ticks} full-plane ticks; {audit.size} bytes")
    print(f"SHA-256 {audit.digest.hexdigest()}")


if __name__ == "__main__":
    main()
