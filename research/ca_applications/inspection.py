"""Read a settled field through exits. All experiments are CPU-only.

The corner experiment observes a port per isolated pulse. The general scan
uses one yes/no test at a time, with access to all west input rows.
"""

from collections import Counter, defaultdict
from itertools import combinations
from math import comb

from events import Frame, Grid, count, require


def play(grid, bits):
    after, path = grid.walk(bits, 0)
    # Indices strictly increase along the path, so the highest is the last site.
    end = path.bit_length()-1
    y, x = divmod(end, grid.width)
    port = grid.width+y if bits & (1 << end) else x
    return after, port


def period(grid):
    """Smallest number of isolated corner inputs restoring any initial field."""
    p = 1
    for x in range(grid.width):
        for y in range(grid.height):
            paths = comb(x+y, x)
            p = max(p, (1 << (x+y+1)) // (paths & -paths))
    return p


def words(n):
    """Exhaust all fields, and compare each one-step transition to tick routing."""
    g = Grid(n, n)
    # The independent tick simulator has an extra detector on each exit.
    # Each detector points out of the expanded field for its first visit.
    width = n+1
    frame = Frame(Grid(width, width), (1,)+(0,)*(2*n), ())
    ports = [n*width+x for x in range(n)]+[n+width*y for y in range(n)]
    border = sum(1 << i for i in ports[n:])

    def pad(state):
        row = (1 << n)-1
        return sum(((state >> (y*n)) & row) << (y*width) for y in range(n))

    nxt, notes = [], []
    for state in range(1 << g.size):
        after, port = play(g, state)
        check = frame.run(pad(state) | border)
        expected = (pad(after) | border) ^ (1 << ports[port])
        require(check.state == expected and not check.mergers, "wrong one-pulse state or port")
        nxt.append(after)
        notes.append(port)
    result = []
    length = period(g)
    for i in range(len(nxt)):
        word = bytearray()
        j = i
        for _ in range(length):
            require(j != i or not word, "premature return")
            word.append(notes[j])
            j = nxt[j]
        require(j == i, "corner clock failed to restore")
        result.append(bytes(word))
    return result


def partitions(n, prefix=(0,)):
    """All fixed port groupings, identifying group names up to relabeling."""
    if len(prefix) == n:
        yield prefix
        return
    for label in range(max(prefix)+2):
        yield from partitions(n, prefix+(label,))


def separation(code, pair):
    """Any two words with <=3 differing positions agree on a whole quarter."""
    size = len(code[0])//4
    require(len(code[0]) == 4*size, "expected four equal blocks")
    comparisons = 0
    for start in range(0, 4*size, size):
        buckets = defaultdict(list)
        for word in code:
            buckets[word[start:start+size]].append(word)
        for group in buckets.values():
            for a, b in combinations(group, 2):
                require(sum(i != j for i, j in zip(a, b)) >= 4, "distance below four")
                comparisons += 1
    a, b = (code[j] for j in pair)
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    require(len(diff) == 4, "upper bound witness changed")
    return comparisons, diff


def decoder(code, n):
    """Bounded-distance table; the error can affect the observed port only."""
    table = {}
    for i, word in enumerate(code):
        table[word] = i
        for t, value in enumerate(word):
            for port in range(2*n):
                if value != port:
                    seen = word[:t]+bytes([port])+word[t+1:]
                    require(seen not in table, "ambiguous correction")
                    table[seen] = i
    require(len(table) == len(code)*(1+len(code[0])*(2*n-1)), "overlapping neighborhoods")
    return table


def corner(n, pair):
    code = words(n)
    p = len(code[0])
    require(len({bytes(sorted(w)) for w in code}) == 1, "counts reveal initial state")
    sizes = []
    for t in range(1, p+1):
        sizes.append(len({w[:t] for w in code}))
        if sizes[-1] == len(code):
            break
    require(sizes[-1] == len(code), "ambiguous exit streams")
    seen = {}
    for i, word in enumerate(code):
        key = word[:len(sizes)-1]
        if key in seen:
            witness = seen[key], i
            break
        seen[key] = i
    print(n, "×", n, "period", p, "prefix classes", sizes, "last tie", witness)
    print("distance 4: (comparisons including repeats, differing positions), witness:",
          separation(code, pair), pair)
    print("side only", len({bytes(c//n for c in w) for w in code}),
          "flight time only", len({bytes(c % n for c in w) for w in code}))
    if n == 3:
        table = decoder(code, n)
        require(all(table[w] == i for i, w in enumerate(code)), "wrong clean reading")
        print("unique clean and one-error observations", len(table))
        best = Counter()
        for groups in partitions(2*n):
            k = max(groups)+1
            values = len({bytes(groups[i] for i in w) for w in code})
            best[k] = max(best[k], values)
        print("max states by number of exit groups", dict(sorted(best.items())))
    return sizes


def trains(width, height):
    """One input train per row, entirely independent of the unknown bits."""
    q = 1 << width
    incoming = [0]*width
    for _ in range(height):
        offset = sum(v << i for i, v in enumerate(incoming))
        carry = q+(-offset % q)
        yield carry
        for x in range(width):
            carry, odd = divmod(carry+incoming[x], 2)
            require(not odd, "unbalanced site")
            incoming[x] = carry


def scan(width, height):
    """An extra east column implements exit detectors; it cannot affect the field."""
    g = Grid(width+1, height)
    lengths = tuple(trains(width, height))
    inputs = [0]*(sum(lengths)+width+height-1)
    probes = []
    start = 0
    for y, length in enumerate(lengths):
        left = y*g.width
        inputs[start:start+length] = [1 << left]*length
        probes.extend((start+j+width, left+width) for j in range(1 << width))
        start += length+1
    return Frame(g, tuple(inputs), tuple(probes)), lengths


def decode(answer, width, lengths):
    q = 1 << width
    source = 0
    for y, length in enumerate(lengths):
        hits = answer & ((1 << q)-1)
        require(count(hits) == 1, "expected one overflow per read window")
        initial = (length-hits.bit_length()) % q
        source |= initial << (width*y)
        answer >>= q
    require(not answer, "extra reading")
    return source


def inspect(width, height, states):
    frame, lengths = scan(width, height)
    mask = (1 << width)-1

    def pad(state):
        return sum(((state >> (width*y)) & mask) << ((width+1)*y) for y in range(height))

    keep = pad((1 << (width*height))-1)
    for state in states:
        start = pad(state)
        r = frame.run(start)
        require(not r.mergers and r.state & keep == start, "scan perturbed field at drain")
        require(decode(r.answer, width, lengths) == state, "wrong recovered field")
    return len(states)


def verify():
    require(len(corner(3, (2, 10))) == 11, "shortest corner read changed")
    require(len(corner(4, (1, 8929))) == 21, "shortest corner read changed")
    total = sum(inspect(w, h, range(1 << (w*h))) for w in range(1, 5) for h in range(1, 5))
    print("all row scans through 4×4:", total)
    for n in (3, 4, 8, 16, 90):
        h = n if n != 90 else 120
        lengths = tuple(trains(n, h))
        print("width, height, launches, scheduled ticks with detectors:",
              n, h, sum(lengths), sum(lengths)+n+h-1)
    inspect(8, 8, (0, 1, 0xA42D1F06355CAB18, (1 << 64)-1))


if __name__ == "__main__":
    verify()
