"""Offline checks of the actual circuit widths, independent of language examples."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preference as net


def planes(width):
    # One lane for each number. An input pin alternates blocks of 0s and 1s.
    n = 1 << width
    return [net.number((j >> b) & 1 for j in range(n)) for b in range(width)]


def freeze():
    # The decision for each counter pair is independent. Give all pairs the
    # same value, check every left/right input and every output location.
    n = 1 << net.COUNT
    mask = (1 << n)-1
    right = planes(net.COUNT)
    for x in range(n):
        left = [v*mask for v in net.bits(x, net.COUNT)]
        expected = mask ^ ((1 << (x+1))-1)
        assert net.freeze().run((left+right)*net.CELLS, mask) == (expected,)*net.CELLS
    return n*n


def location():
    n = 1 << net.LENGTH
    mask = (1 << n)-1
    right = planes(net.LENGTH)
    for x in range(n):
        left = [v*mask for v in net.bits(x, net.LENGTH)]
        order = (1 << x, mask ^ ((1 << (x+1))-1), (1 << x)-1)
        for i in range(4):
            matches = tuple(mask if j == i else 0 for j in range(4))
            product_flags = tuple(a & b for a in matches for b in order)
            pins = [v*mask for v in net.bits(i, 2)] + left + right
            assert net.address().run(pins, mask) == (mask, *order, *matches, *product_flags)
    return 4*n*n


def write():
    # Every combination of reward bits, completion bits and active address.
    state = tuple(z for i in range(net.CELLS) for k in (1, 2)
                  for z in net.bits((i+1)*k, net.COUNT))
    total = 0
    for l, r in product(range(2), repeat=2):
        for u, v in [(1, 1), (1, 73), (73, 1)]:
            a = net.address().run(net.inputs(l, r, u, v))
            for e, f, x, y in product(range(2), repeat=4):
                new = net.write().run((e, f, x, y, *a, *state))
                assert not any(new[net.WIDTH:])
                for j in range(2*net.CELLS):
                    block = slice(j*net.COUNT, (j+1)*net.COUNT)
                    delta = net.number(new[block]) - net.number(state[block])
                    assert delta == int(e and f and x != y and (x, y)[j % 2] and a[j//2])
                    total += 1
    return total


def select():
    # Cover every possible committed table in each family concurrently.
    width = max(net.BANKS.values())
    mask = (1 << (1 << width))-1
    votes = planes(width)
    tables = [x for n in net.BANKS.values() for x in votes[:n]]
    for i in range(4):
        for j, (u, v) in enumerate([(2, 2), (2, 3), (3, 2)]):
            flags = net.address().run(net.inputs(*net.bits(i, 2), u, v))
            out = net.select().run((*(x*mask for x in flags), *tables), mask)
            assert out == (votes[0], votes[j], votes[i], votes[3*i+j])
    return 12 * (1 << width)


if __name__ == '__main__':
    assert __debug__
    print('Counter pairs:', freeze())
    print('Address inputs:', location())
    print('Counter transitions:', write())
    print('Joint table/address combinations:', select())
