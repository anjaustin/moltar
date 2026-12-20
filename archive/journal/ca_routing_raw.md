# Conditional routing: test cases and CPU replay

The [two-stage reference](../research/aie_file_input/network_test.py) models the measured AIE arithmetic. These tests use that Python reference only. No phone, driver, camera or vendor library is involved. The inputs are two binary planes, one for moving pulses and one for stored switch positions. All ticks use the same coefficients. Only the first two output channels feed the next tick. The extra read of hidden channel 1 observes northbound departures.

## Test cases

1. **Local behavior.** Vary both bits at the center, west and south sites. These six bits give all 64 local inputs relevant to the rule. Check both output bits.
2. **Address selection.** Place the least significant bit at the west end of each eight-cell row. Inject one pulse there. Check where it leaves the row and how long it takes. An all-ones row must produce an eastward carry.
3. **Arithmetic.** Use every eight-bit starting value and compare the row after each tick with the expected partial increment. Nine-cell spacing keeps the eight-tick experiments independent.
4. **Persistent state.** Inject 16 identical pulses, one per tick, starting with a blank row. Check the stored value plus pending carries, then allow time for the last carry to settle. A departure's input tick is its departure tick minus its column.
5. **Collision.** Aim two simultaneous pulses at one cell. The local OR must merge them. Counting arrivals individually would require different rules or timing.

## Reproduce

Run the following with `python3` from `research/aie_file_input/`. The checks use Python assertions, so leave optimization off.

```python
from itertools import product
import network_test as n

W, N = n.WIDTH, n.N
mix = (6, 6, 16, -16, -16, 16) + (0,) * 10
weights = [0] * n.FILTER_COUNT
for out, hidden, tap, gain in ((0, 0, 3, 8), (0, 1, 7, 8),
                               (1, 1, 4, 16), (1, 2, 4, 16)):
    weights[(8*out + hidden)*9 + tap] = gain
n.encode(bytes(2*N), mix, weights)  # Verify the runner accepts this configuration.

def tick(p, b):
    maps = n.reference(bytes(p) + bytes(b), mix, weights)
    output = maps["loop66"]
    assert max(output) <= 1
    return output[::16], output[1::16], maps["loop65"][2::16]

cases = list(product(range(2), repeat=6))
p, b = bytearray(N), bytearray(N)
sites = [(2 + 4*(i//8))*W + 2 + 4*(i%8) for i in range(64)]
for k, case in zip(sites, cases):
    p[k], b[k], p[k-1], b[k-1], p[k+W], b[k+W] = case
pn, bn, _ = tick(p, b)
for k, (s, r, west, wr, south, sr) in zip(sites, cases):
    assert pn[k] == ((west and wr) or (south and not sr))
    assert bn[k] == (s ^ r)

def first_zero(x):
    return (x ^ (x+1)).bit_length() - 1

bases = [(1 + 9*(i//13))*W + 9*(i%13) for i in range(128)]
for start in (0, 128):
    p, b = bytearray(N), bytearray(N)
    for x, k in enumerate(bases, start):
        p[k] = 1
        b[k:k+8] = bytes((x >> i) & 1 for i in range(8))
    for t in range(1, 9):
        p, b, _ = tick(p, b)
        for x, k in enumerate(bases, start):
            j = first_zero(x)
            partial = ((x+1) & ((1 << t)-1)) | ((x >> t) << t)
            assert sum(b[k+i] << i for i in range(8)) == partial
            assert p[k-W:k-W+8] == bytes(i == j == t-1 for i in range(8))
            assert p[k:k+9] == bytes(i == t and t <= j for i in range(9))

p = b = bytes(N)
departures = []
for t in range(23):
    assert p[W] == 0
    p = p[:W] + bytes([t < 16]) + p[W+1:]
    p, b, north = tick(p, b)
    departures.extend((t-i, i) for i in range(8) if north[W+i])
    assert sum((b[W+i]+p[W+i]) << i for i in range(8)) == min(t+1, 16)
assert sorted(departures) == [(i, first_zero(i)) for i in range(16)]
assert sum(b[W+i] << i for i in range(8)) == 16

p, b = bytearray(N), bytearray(N)
k = 44*W + 50
p[k-1] = b[k-1] = p[k+W] = 1
pn, _, _ = tick(p, b)
assert pn[k] == sum(pn) == 1
print("64 local cases; 256 increments; 2,048 partial words; 16 streamed pulses; collision merged")
```
