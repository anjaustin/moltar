"""Recover from one corrupt calibration with frozen banks and clocked copies.

Three rounds, one shared cellular voter, one new working bank. All times and
connections are fixed. Old banks can influence later ticks only via delayed
copies of occupancy taken before retirement.
"""

import json
from collections import Counter
from functools import lru_cache
from itertools import product

from circuit import (
    Engine,
    Program,
    Wire,
    audit,
    count,
    fixture,
    oracle,
    outputs,
    reader,
    record,
    require,
    simulate,
    sweep,
)

WIDTH = 92
VOTE = 3*WIDTH
FINAL = VOTE+12
BANKS = (0, WIDTH, 2*WIDTH, FINAL)


def labels(code):
    return tuple((code >> k) & 1 for k in range(4))


@lru_cache(maxsize=16)
def training(code):
    if not 0 <= code < 16:
        raise ValueError("four majority bits required")
    return fixture.fixture(tuple((b,)*3 for b in labels(code)))[0]


def compile_recovery(*, cut_pin=None):
    """Reserve the raw teaching slots. Only their individual samples vary."""
    base, links, snapshots, early, final = [], [], [], [], []
    example = training(0)
    voter = fixture.VOTER
    frame = reader(8)[0]
    boards = example.boards*3+(voter.grid,)+frame.boards
    require(sum(b.size for b in example.boards) == WIDTH and voter.grid.size == 12, "layout")

    def vote(pin, after_two):
        # Reuse a balanced three-input majority. At the checkpoint the third
        # input is fixed low, so the marker tests both eligibility signals.
        start = len(base)
        base.extend(v << VOTE for v in voter.inputs)
        for j, t in enumerate(snapshots):
            site = j*WIDTH+5*pin+2
            dest = VOTE+3*j
            base[start+4] ^= 1 << dest  # replace that fixed false row by two timed rails
            positive = t+1 if after_two else t+2
            negative = t+2 if after_two else t+1
            links.extend((Wire(positive, site, start, dest), Wire(negative, site, start+4, dest)))
        t, site = voter.probes[0]
        tap = (start+t, VOTE+site)
        if after_two:
            early.append(tap)
        else:
            final.append(tap)
            if pin != cut_pin:
                links.append(Wire(*tap, start+t+1, FINAL+5*pin))

    for j in range(3):
        start = len(base)
        shift = j*WIDTH
        links.extend(Wire(start+t, shift+i, start+u, shift+k) for t, i, u, k in example.links)
        base.extend([0]*len(example.base))
        snapshots.append(len(base))
        drive = sum(2 << (shift+5*i) for i in range(8))
        base.extend((drive, drive, 0))
        if j:
            for i in range(8):
                vote(i, j == 1)
    return Program(boards, tuple(base), tuple(links)).check(), snapshots, early, final


def inputs(program, snapshots, codes):
    events = list(program.base)
    require(len(codes) == 3, "need three rounds")
    for j, (end, code) in enumerate(zip(snapshots, codes)):
        p = training(code)
        require(p.links == training(0).links, "teacher changed wiring")
        events[end-len(p.base):end] = [v << (j*WIDTH) for v in p.base]
    return tuple(events)


def pick(trace, taps):
    return sum(((trace[t].active >> j) & 1) << i for i, (t, j) in enumerate(taps))


def locked(trace, snapshots):
    """Per-tick test, including the unwritten switches and terminal sinks."""
    n = 0
    for j, t in enumerate(snapshots):
        mask = ((1 << WIDTH)-1) << (j*WIDTH)
        for s in trace[t+3:]:
            require(not (s.active & mask), "retired bank was touched")
            n += WIDTH
    return n


def rawclasses():
    """A representative per four-majority word is sufficient at the snapshot."""
    triples = tuple(product((0, 1), repeat=3))
    states = {}
    for groups in product(triples, repeat=4):
        votes, state, live, _ = fixture.run(groups)
        expect = tuple(int(sum(g) >= 2) for g in groups)
        require(votes == expect and live == fixture.oracle(expect), "wrong raw observation")
        require(states.setdefault(expect, state) == state, "extra dependence on triplet")
    require(len(states) == 16, "missing majority word")
    return states


def final_reader(program):
    p, taps = sweep(False)
    # The direct reader's last two voter rectangles are never addressed.
    reader_program = Program(program.boards, tuple(x << FINAL for x in p.base),
                             tuple(Wire(t, i+FINAL, u, j+FINAL) for t, i, u, j in p.links))
    return Engine(reader_program), [(t, site+FINAL) for t, site in taps]


def recover():
    p, snapshots, early, final = compile_recovery()
    engine = Engine(p)
    reader_engine, taps = final_reader(p)
    results, bounded, sides = Counter(), Counter(), Counter()
    validated = {}
    visits, messages = [], []
    representatives = rawclasses()
    valid = {pin: sum(int(bool(pin & x)) << i for i, x in enumerate(fixture.DRIVES)) for pin in fixture.PINS}
    for codes in product(range(16), repeat=3):
        schedule = inputs(p, snapshots, codes)
        trace = engine.run(inputs=schedule)
        hits, frozen, _ = audit(trace, banks=BANKS)
        visits.append(hits)
        messages.append(sum(trace[w.tick].active >> w.site & 1 for w in p.links))
        results["trials"] += 1
        require(sum(count(v) for v in schedule) == 576, "variable launch count")
        results["record_bit_ticks"] += frozen
        results["retired_site_ticks"] += locked(trace, snapshots)
        a, b, c = (fixture.oracle(labels(code)) for code in codes)
        for j, live in enumerate((a, b, c)):
            snap = snapshots[j]
            before = (trace[snap-1].bits >> (j*WIDTH)) & ((1 << WIDTH)-1)
            require(before == representatives[labels(codes[j])], "wrong bank before snapshot")
            require(record(8, trace[snap+1].active >> (j*WIDTH), 2) == live and
                    record(8, trace[snap+2].active >> (j*WIDTH), 2) == 255 ^ live, "snapshot rails")
        allowed = pick(trace, early)
        require(allowed == a & b, "bad checkpoint")
        require(all(not (trace[t+6].bits >> VOTE & 4095) for t, _ in early+final), "voter failed to restore")
        last = trace[-1].bits
        written = pick(trace, final)
        live = 255 ^ record(8, last >> FINAL, 0)
        require(written == 255 ^ live == record(8, last >> FINAL, 1), "wrong new record")
        winners = sum(pin for pin in fixture.PINS if codes.count(valid[pin]) >= 2)
        require(live == winners, "incorrect final winner")
        results["authorized" if allowed else "hold"] += 1
        results["chosen" if live else "reject"] += 1
        results["writes"] += sum(count(record(8, last >> shift, 0)) for shift in BANKS)
        # Query each distinct final switch field once. No channel leads from
        # sealed banks into this later clock. Check that claim in the trace.
        key = last >> FINAL
        if key not in validated:
            require(trace == simulate(Program(p.boards, schedule, p.links)), "scalar recovery mismatch")
            q = reader_engine.run(last)
            require(q == simulate(reader_engine.program, last), "scalar query mismatch")
            require(not any(s.active & ((1 << FINAL)-1) for s in q), "query escaped new bank")
            require(all(not (record(8, s.active >> FINAL, 0)) for s in q), "new record reactivated")
            answer = outputs(q, taps)
            require(answer == bytes(oracle(live, x) for x in range(256)), "bad corrected answer")
            validated[key] = answer
            results["read_site_ticks"] += len(q)*VOTE
            sides[str(count(live))] += 1
        for pin, good in valid.items():
            faults = 3-codes.count(good)
            if faults <= 1:
                require(allowed in (0, pin) and live == pin, "failed within budget")
                bounded["cases"] += 1
                bounded["early_decisions" if allowed else "held"] += 1
                bounded["rescued_wrong_first"] += bool(a and a != pin)
                bounded["rescued_empty_first"] += not a
            elif faults == 2:
                bounded["two_wrong" if live else "two_rejected"] += 1
    require(len(validated) == 9, "unexpected terminal states")
    peak = max(sum(w.tick <= k < w.later for w in p.links) for k in range(len(p.base)))
    return {"switches": sum(g.size for g in p.boards), "ticks": len(p.base), "copies": len(p.links),
            "peak_pending_copy_slots": peak, "max_copy_delay": max(w.later-w.tick for w in p.links),
            "retire_at": [v+3 for v in snapshots], "check_at": early[-1][0], "final_at": final[-1][0],
            "visits": [min(visits), max(visits)], "messages": [min(messages), max(messages)],
            "actual": results, "target_weighted": bounded, "read_fields_by_winners": sides}


if __name__ == "__main__":
    print(json.dumps(recover(), indent=2, sort_keys=True))
