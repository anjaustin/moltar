"""Keep the prior circuit idle while an independent column reads fresh inputs."""

from dataclasses import dataclass, replace

from fabric import Frame, Grid
from test_prior import PREDICT, SETUP, TAIL, chained, pair

GRID = Grid(7, 2)
READER = (1 << 6) | (1 << 13)
CORE = GRID.full ^ READER


def extend(f):
    """Insert an empty column after the old x=5. East exits now enter it."""
    inputs = tuple((m & 63) | ((m >> 6) << 7) for m in f.inputs)
    probes = tuple((t, i if i < 6 else i+1) for t, i in f.probes)
    return Frame(GRID, inputs, probes)


def enroll(a, b):
    # Issue the forecast once, at the end of enrollment.
    if a not in (0, 1) or b not in (0, 1):
        raise ValueError("two bits required")
    initial = replace(pair(a, b, "enroll"), probes=())
    return extend(chained(SETUP, initial, PREDICT))


def sense(a, b):
    """Only site 6 is driven. Its third visit goes up to site 13."""
    if a not in (0, 1) or b not in (0, 1):
        raise ValueError("two bits required")
    events = [0]*8
    for t in (0, 1 if a else 4, 2 if b else 6, 7):
        events[t] = 1 << 6
    return Frame(GRID, tuple(events), ((3, 13),))


# The same correction and forecast frames for every mismatch. No data replay.
REPAIR = extend(chained(TAIL[1], PREDICT))


@dataclass(frozen=True)
class Frozen:
    """The host keeps the last issued forecast. Only a repair may replace it."""

    field: int
    forecast: int

    @classmethod
    def start(cls, a, b):
        out = enroll(a, b).run(0)
        return cls(out.state, out.answer)

    def check(self, a, b, *, repair=False):
        """Return the observation and the next locked machine.

        A mismatch is advisory by default. A repair request applies to this
        check only. Agreement always leaves the twelve original sites idle.
        """
        if not isinstance(repair, bool):
            raise TypeError("repair must be a boolean")
        reading = sense(a, b).run(self.field)
        if not repair or self.forecast == reading.answer:
            return reading.answer, Frozen(reading.state, self.forecast)
        updated = REPAIR.run(reading.state)
        if updated.answer != reading.answer:
            raise ValueError("forecast and field disagree; repair rejected")
        return reading.answer, Frozen(updated.state, updated.answer)
