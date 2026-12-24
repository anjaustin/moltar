"""Control the response to a later pulse on the archived nine-site board.

Run with python3.12 -IBS build/cog-to-cogs/write-control/control.py.
The only computation between launch and drain is learn.simulate. Enumeration
and checks below describe the device and never choose a pulse at run time.
"""
from collections import Counter, deque
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]/"archive/research/ca_routing"
sys.path.insert(0, str(SRC))
from fabric import Grid, gate
from learn import Program, Wire, simulate

BOARD = Grid(3, 3)
READS = tuple(gate(i & 1, i >> 1) for i in range(4))
V, U = READS[2], READS[3]
E = gate(0, 0, late_b=4)
D = gate(0, 0, late_b=6)
FRAMES = tuple(gate(a, b, late_b=t) for a, b, t in product((0, 1), (0, 1), (4, 5, 6)))


def controller():
    """V U D E D V' [EE if V] [EE if V'] DD [DD if V] [DD if U].

    V,U are the initial answers on 01 and 11. The second 01 is V'.
    DED toggles sensitivity. It sometimes also moves the operation by two
    positions in the four-operation cycle, in which case V and V' differ.
    Each 1 sends two E frames. Four E frames restore the board. The last
    three DD pairs provide physical restoration after a second invocation.
    """
    base, links = [], []

    def emit(frame, source=None):
        start = len(base)
        for mask in frame.inputs:
            if source is not None:
                for k in range(BOARD.size):
                    if (mask >> k) & 1:
                        links.append(Wire(*source, len(base), k))
                mask = 0
            base.append(mask)
        ((tick, site),) = frame.probes
        return start+tick, site

    before, other = emit(V), emit(U)
    for f in (D, E, D):
        emit(f)
    after = emit(V)
    for f, source in ((E, before), (E, after), (D, None), (D, before), (D, other)):
        emit(f, source)
        emit(f, source)
    return Program((BOARD,), tuple(base), tuple(links)).check()


def operation(s):
    return "".join(str(r.query(s)) for r in READS)


def writable(s):
    return operation(s) != operation(D.run(s).state)


def toggle(s, t):
    return operation(s) == operation(t) and writable(s) != writable(t)


def closure():
    found = {0}
    while True:
        new = found | {frame.run(s).state for s in found for frame in FRAMES}
        if new == found:
            return tuple(sorted(found))
        found = new


def open_loop(states):
    """Explore every fixed word over these 12 frames by its map on the closure."""
    transitions = {tuple(f.run(s).state for s in states) for f in FRAMES}
    moves = [dict(zip(states, t)) for t in transitions]
    found, queue = {states}, deque([states])
    while queue:
        word = queue.popleft()
        for move in moves:
            after = tuple(move[s] for s in word)
            if after not in found:
                found.add(after)
                queue.append(after)
    good = {(s, t) for s in states for t in states if toggle(s, t)}
    hist = Counter(sum(pair in good for pair in zip(states, w)) for w in found)
    return dict(frame_types=len(FRAMES), transitions=len(transitions), distinct_maps=len(found),
                affected_states_histogram=hist, best=max(hist))


def analyze():
    program = controller()
    cut = Program(program.boards, program.base, ()).check()
    states = closure()
    # Verify a compact description of every allowed transition. q is the
    # operation's index in the E cycle; c is the central orientation.
    cycle = ("0001", "0000", "0010", "0011")
    def mode(s):
        return cycle.index(operation(s)), (s >> 4) & 1
    checked = 0
    for s in states:
        q, c = mode(s)
        assert writable(s) == (c == 0)
        for a, b, t in product((0, 1), (0, 1), (4, 5, 6)):
            r = gate(a, b, late_b=t).run(s)
            assert r.answer == int(cycle[q][a+2*b])
            expected = q, c
            if (a, b, t) == (0, 0, 4):
                expected = (q+1) % 4, 1-c
            elif b == 0 and t == 6:
                expected = q ^ (1-c), c
            assert mode(r.state) == expected
            checked += 1

    records = []
    for s in states:
        trace = simulate(program, s)
        final = trace[-1].bits
        second = simulate(program, final)[-1].bits
        without = simulate(cut, s)[-1].bits
        assert final in states and toggle(s, final) and second == s
        assert not any(step.pending for step in trace[11::12])
        records.append(dict(start=s, after=final, twice=second, before_table=operation(s),
                            after_table=operation(final), D_changes_before=writable(s),
                            D_changes_after=writable(final), D_before=operation(D.run(s).state),
                            D_after=operation(D.run(final).state), success_without_links=toggle(s, without),
                            temporary_change=any(operation(step.bits) != operation(s) for step in trace[11::12])))
    return dict(scope="Blank 3x3 board closed under (A,B,late_b) with binary A,B and late_b in {4,5,6}",
                sources={p.name:sha256(p.read_bytes()).hexdigest() for p in
                         (Path(__file__), SRC/"fabric.py", SRC/"learn.py")},
                input_order=["00", "10", "01", "11"], reachable=len(states),
                operations=len(set(map(operation, states))), distinguishable_modes=len(set(map(mode, states))),
                transitions_checked=checked, fixed_frame_sequences=open_loop(states),
                closed_loop=dict(sites=BOARD.size, ticks=len(program.base), delayed_copies=len(program.links),
                                 fixed_input_pulses=sum(mask.bit_count() for mask in program.base),
                                 preserved_and_toggled=sum(toggle(r["start"], r["after"]) for r in records),
                                 exact_restoration_twice=sum(r["twice"] == r["start"] for r in records),
                                 temporary_changes=sum(r["temporary_change"] for r in records),
                                 success_without_links=sum(r["success_without_links"] for r in records)),
                records=records)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use Python with assertions")
    print(json.dumps(analyze(), sort_keys=True, indent=2))
