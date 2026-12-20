"""A simulated fixture: which one of eight inputs does this output copy?

Two voting rectangles drive an existing learner entirely by timed bit copies.
The circuit sees sample triples. The conventional decoder is only an oracle.
"""

from collections import Counter
from functools import lru_cache
from itertools import product

from events import count, require, vote
from identify import compile_history
from learn import Program, Wire, record, simulate

PINS = tuple(1 << j for j in range(8))
DRIVES = (0xAA, 0xCC, 0xF0, 0x69)
SIZE = 5*len(PINS)+4*(len(PINS)-1)
VOTER = vote((0, 0, 0), 2)
LEAD = VOTER.probes[0][0]+1  # sample the two votes one tick before the label phase


def compile_pins(history, *, cut=False):
    return compile_history(history, bank=PINS, width=8, cut=cut)


@lru_cache(maxsize=32)
def layout(n, cut=False, drives=DRIVES):
    """Reserve the teacher slots. Their only drivers are the two voter taps."""
    if not 0 <= n <= len(drives):
        raise ValueError("unknown fixture pattern")
    p, _, strobes = compile_pins([(x, "withhold") for x in drives[:n]], cut=cut)
    links = list(p.links)
    _, site = VOTER.probes[0]
    for tick in strobes:
        for polarity in (0, 1):
            src = SIZE+polarity*VOTER.grid.size+site
            for j in range(len(PINS)):
                for offset in (0, 4):
                    links.append(Wire(tick-1, src, tick+6*polarity+offset, 5*j+3))
    return Program(p.boards+(VOTER.grid,)*2, p.base, tuple(links)).check(), strobes


def fixture(groups, *, cut=False, drives=DRIVES):
    """Compile polarity rails from each raw reading without a majority decision."""
    p, strobes = layout(len(groups), cut, drives)
    events = list(p.base)
    for strobe, readings in zip(strobes, groups):
        if len(readings) != 3 or any(v not in (0, 1) for v in readings):
            raise ValueError("expected three binary observations")
        for polarity in (0, 1):
            f = vote(tuple(v == polarity for v in readings), 2)
            offset = SIZE+polarity*f.grid.size
            for t, mask in enumerate(f.inputs):
                events[strobe-LEAD+t] |= mask << offset
    return Program(p.boards, tuple(events), p.links), strobes


def check_records(trace, strobes, start=0):
    old = record(8, start, 0)
    allowed = {s+j for s in strobes for j in (4, 10)}
    locked = 0
    for t, step in enumerate(trace):
        new = record(8, step.bits, 0)
        require(not old & ~new and record(8, step.active, 0) == (new ^ old), "reactivated exclusion")
        require(new == old or t in allowed, "write outside the allowed ticks")
        locked += count(old)
        old = new
    require(record(8, trace[-1].bits, 1) == old, "working copy disagrees at drain")
    return old, locked


def run(groups, *, cut=False, drives=DRIVES):
    if not groups:
        return (), 0, 255, 0
    p, strobes = fixture(groups, cut=cut, drives=drives)
    trace = simulate(p)
    _, site = VOTER.probes[0]
    outcomes = []
    for strobe in strobes:
        pulses = trace[strobe-1].active >> (SIZE+site)
        a, b = pulses & 1, (pulses >> VOTER.grid.size) & 1
        require(a+b == 1, "invalid dual output")
        outcomes.append(b)
        require(trace[strobe-LEAD+len(VOTER.inputs)-1].bits >> SIZE == 0, "voters failed to restore")
    excluded, locked = check_records(trace, strobes)
    return tuple(outcomes), trace[-1].bits, 255 ^ excluded, locked


def oracle(transcript):
    return sum(pin for pin in PINS if all(bool(pin & d) == y for d, y in zip(DRIVES, transcript)))


def questions():
    history = [(x ^ mask, None) for x in range(256) for mask in (0, 255)]
    p, taps, _ = compile_pins(history)
    return Program(p.boards+(VOTER.grid,)*2, p.base, p.links), taps


def validate_answers(taps, trace, state, survivors):
    check_records(trace, (), state)
    out = [(trace[t].active >> i) & 1 for t, i in taps]
    results = Counter()
    for x, pair in enumerate(zip(out[::2], out[1::2])):
        # Enumerate the possible values of the actual pin, independently.
        possible = {(x >> j) & 1 for j in range(8) if survivors & (1 << j)}
        require(pair == (1 in possible, 0 in possible), "wrong possible outputs")
        results[("reject", "decide", "defer")[len(possible)]] += 1
    return results


def ask(system, state, survivors):
    p, taps = system
    return validate_answers(taps, simulate(p, state), state, survivors)


def verify():
    system = questions()
    states = {}
    totals = Counter()
    triples = tuple(product((0, 1), repeat=3))
    for groups in product(triples, repeat=4):
        votes, state, survivors, locked = run(groups)
        expect = tuple(int(sum(g) >= 2) for g in groups)
        require(votes == expect and survivors == oracle(expect), "majority or learner error")
        require(states.setdefault(votes, state) == state, "residual dependence on individual readings")
        totals["raw_histories"] += 1
        totals["writes"] += 8-count(survivors)
        totals["frozen_bit_ticks"] += locked
    require(len(states) == 16, "missing transcript")
    for votes, state in states.items():
        survivors = oracle(votes)
        require(count(survivors) == sum(votes) % 2, "bad parity check")
        totals.update(ask(system, state, survivors))

    # Check all shorter transcripts, including the empty and ambiguous banks.
    prefix = Counter()
    for n in range(4):
        for labels in product((0, 1), repeat=n):
            groups = tuple((b,)*3 for b in labels)
            _, state, survivors, _ = run(groups)
            require(survivors == oracle(labels), "bad prefix")
            prefix.update(ask(system, state, survivors))
    # Cutting only the exclusion path should leave all eight possible pins.
    _, state, survivors, _ = run(((1,)*3, (0,)*3, (1,)*3, (1,)*3), cut=True)
    require(survivors == 255, "cut failed")
    cut = ask(system, state, survivors)

    # Reweight the measured states by all physical pin choices. No pin ID
    # participates in the cellular simulation. A majority error means at
    # least two wrong raw readings in that particular triplet.
    outcomes = Counter()
    for pin in PINS:
        for votes, state in states.items():
            errors = sum(bool(d & pin) != y for d, y in zip(DRIVES, votes))
            survivors = 255 ^ record(8, state, 0)
            label = "reject" if not survivors else "right" if survivors == pin else "wrong"
            outcomes[errors, label] += 4**4  # four triples yield each specified vote
    require(outcomes == {(0, "right"): 2048, (1, "reject"): 8192, (2, "wrong"): 12288,
                         (3, "reject"): 8192, (4, "wrong"): 2048}, "fault model mismatch")
    print("four lessons:", dict(totals))
    print("short prefixes:", dict(prefix), "cut:", dict(cut))
    print("weighted by all pin identities:", dict(sorted(outcomes.items())))
    for n in (3, 4):
        p, _ = layout(n)
        print(n, "patterns:", sum(g.size for g in p.boards), "switches,", len(p.base),
              "ticks,", len(p.links), "scheduled copies")
        for stuck in (0, 1):
            _, _, possible, _ = run(((stuck,)*3,)*n)
            print("stuck at", stuck, "surviving mask", possible)


if __name__ == "__main__":
    verify()
