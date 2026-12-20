"""Two bits per site, open north/east edges. Pure Python; no device access."""

from dataclasses import dataclass
from functools import lru_cache

# Truth table bit a + 2*b. Opcode 16 adds a, b and carry. The words below
# are states reached by shortest boundary histories, not transition rules.
ADD = 16
TILES = (32685, 32692, 32538, 32529, 32758, 32502, 32738, 32494, 32766,
         32298, 29142, 32342, 32757, 31402, 32734, 32501, 9180)


@dataclass(frozen=True)
class Grid:
    width: int
    height: int

    def __post_init__(self):
        if self.width < 1 or self.height < 1:
            raise ValueError("empty rectangle")

    @property
    def size(self):
        return self.width * self.height

    @property
    def full(self):
        return (1 << self.size) - 1

    @property
    def ports(self):
        """Bottom row, then left column. The origin has two input edges."""
        return tuple(range(self.width)) + tuple(range(0, self.size, self.width))

    @property
    def edges(self):
        """Source masks for moving one place east or north without wrapping."""
        east = self.full ^ sum(1 << (i - 1) for i in range(self.width, self.size + 1, self.width))
        return east, self.full >> self.width

    def walk(self, bits, site):
        """One isolated pulse from injection until exit. Return state and visited sites."""
        if not 0 <= site < self.size:
            raise ValueError("site outside rectangle")
        y, x = divmod(site, self.width)
        path = 0
        while x < self.width and y < self.height:
            mask = 1 << (x + self.width*y)
            path |= mask
            if bits & mask:
                x += 1
            else:
                y += 1
        return bits ^ path, path

    def load(self, bits, history):
        for site in history:
            bits, _ = self.walk(bits, site)
        return bits

    def write_counts(self, old, new):
        """One base-2**width digit per west port, south to north. See README."""
        if (old | new) & ~self.full:
            raise ValueError("state outside rectangle")
        w = self.width
        counts = [0]*w  # no external arrivals from below
        below = [0]*w
        for start in range(0, self.size, w):
            incoming = sum(n << x for x, n in enumerate(below))
            carry = ((new >> start) - (old >> start) - incoming) % (1 << w)
            counts.append(carry)
            for x in range(w):
                visits = below[x] + carry
                carry = (visits + ((old >> (start+x)) & 1)) // 2
                below[x] = visits - carry
        return tuple(counts)

    def settle_counts(self, bits, counts):
        """Evaluate even very long serialized histories by local pulse counts."""
        if len(counts) != len(self.ports) or any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("one nonnegative count per incoming edge required")
        visits = [0] * self.size
        for site, number in zip(self.ports, counts):
            visits[site] += number
        for k, v in enumerate(visits):
            east = (v + ((bits >> k) & 1)) // 2
            bits ^= (v & 1) << k
            if (k+1) % self.width:
                visits[k+1] += east
            if k+self.width < self.size:
                visits[k+self.width] += v - east
        return bits


@dataclass(frozen=True)
class Result:
    answer: int
    state: int
    mergers: tuple  # (arrival tick, mask of destinations with two arrivals)


@dataclass(frozen=True)
class Frame:
    grid: Grid
    inputs: tuple  # bit mask injected at start of each tick
    probes: tuple  # (tick, site) in low-to-high result order

    def query(self, bits):
        """Require a balanced frame. Use run() for intentional state changes."""
        return self.run(bits, balanced=True).answer

    def run(self, bits, *, balanced=False, freeze=False):
        """Update the whole grid at once. Freeze is a negative control."""
        if bits & ~self.grid.full:
            raise ValueError("state outside rectangle")
        start = bits
        w = self.grid.width
        east_mask, north_mask = self.grid.edges
        pulses = once = twice = answer = index = 0
        mergers = []
        for t, injection in enumerate(self.inputs):
            if injection & ~self.grid.full:
                raise ValueError(f"injection outside rectangle at tick {t}")
            if pulses & injection:
                raise ValueError(f"occupied injection at tick {t}")
            pulses |= injection
            if index < len(self.probes) and t == self.probes[index][0]:
                answer |= ((pulses >> self.probes[index][1]) & 1) << index
                index += 1
            if balanced:
                if twice & pulses:
                    raise ValueError(f"third visit at tick {t}")
                twice |= once & pulses
                once |= pulses
            east = (pulses & bits & east_mask) << 1
            north = (pulses & ~bits & north_mask) << w
            if east & north:
                if balanced:
                    raise ValueError(f"pulse merger on arrival at tick {t+1}")
                mergers.append((t+1, east & north))
            if not freeze:
                bits ^= pulses
            pulses = east | north
        if pulses or index != len(self.probes):
            raise ValueError("incomplete frame")
        if balanced and (bits != start or twice != self.grid.full):
            raise ValueError("unrestored state or missing visits")
        return Result(answer, bits, tuple(mergers))


def gate(a, b, *, late_b=5):
    """3x3: move each data pulse before or after the probe.

    Moving the B=0 slot one tick either way permits a controlled merger.
    The frame never reads the program or answer.
    """
    if a not in (0, 1) or b not in (0, 1) or late_b not in (4, 5, 6):
        raise ValueError("expected two bits and a B=0 time slot of 4, 5 or 6")
    events = [2*a, 8*b, 1, 0, 2*(1-a), 0, 1, 4, 0, 64, 0, 0]
    events[late_b] |= 8*(1-b)
    return Frame(Grid(3, 3), tuple(events), ((6, 8),))


@lru_cache(maxsize=256)
def layout(ops):
    """Place 3x5 slices diagonally. Elsewhere a 1 sends the earlier pulse east."""
    if not ops or any(type(op) is not int or not 0 <= op <= ADD for op in ops):
        raise ValueError("supply one opcode (0..16) per slice, low bit first")
    grid = Grid(len(ops)+2, 5*len(ops))
    bits = grid.full
    for i, op in enumerate(ops):
        for k in range(15):
            if not (TILES[op] >> k) & 1:
                y, x = divmod(k, 3)
                bits ^= 1 << (i+x + grid.width*(5*i+y))
    return bits


def schedule(m, a, b, carry=0):
    """Input and observation schedule for m slices. Has no access to opcodes."""
    if m < 1 or carry not in (0, 1) or not 0 <= a < 1 << m or not 0 <= b < 1 << m:
        raise ValueError("invalid width, operand or carry")
    grid = Grid(m+2, 5*m)
    inputs = [0] * (15*m + 3)
    for edge, site in enumerate(grid.ports):
        y, x = divmod(site, grid.width)
        label = 3*m + 1 + edge
        if edge == 1 and carry:
            label = 0
        if edge >= grid.width:
            i, row = divmod(y, 5)
            if row == 0 and (a >> i) & 1:
                label = 2*i + 1
            elif row == 1:
                label = 3*m - i
            elif row == 2 and (b >> i) & 1:
                label = 2*i + 2
        inputs[label+x+y] |= 1 << site
    probes = tuple((3*m + 5 + 5*i, i+2 + (5*i+3)*grid.width) for i in range(m))
    return Frame(grid, tuple(inputs), probes)


def compute(ops, a, b, carry=0):
    """One extra ADD slice with two zero input bits makes the last carry observable."""
    ops = tuple(ops)
    if not ops or a >= 1 << len(ops) or b >= 1 << len(ops):
        raise ValueError("operands need to fit the supplied program")
    return schedule(len(ops)+1, a, b, carry).query(layout(ops + (ADD,)))
