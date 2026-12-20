"""Adversarial experiments. No writes or handset access."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "ca_work"))
import recovery as rec
from circuit import (
    Engine,
    Program,
    audit,
    count,
    fixture,
    lesson,
    outputs,
    record,
    require,
    simulate,
    sweep,
    word,
)

ARCHIVE = "a781e969f4575caa887226303eeba6fddcb2949c0be4518f26650256a22ff8da"
PATTERNS = (170, 204, 240, 105)
VALID = tuple(i+8*(count(i) % 2 == 0) for i in range(8))


def source_check():
    files = [p for d in ("ca_applications", "ca_work", "ca_routing")
             for p in (ROOT / "research" / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files.extend((ROOT / "journal").glob("ca_work*.md"))
    files.append(ROOT / "reports/Learning and computational activity.md")
    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    require(hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == ARCHIVE,
            "original evidence or file set changed")
    return len(manifest)


def response(pins, x):
    values = frozenset((x >> i) & 1 for i in pins)
    return {frozenset(): 0, frozenset([0]): 1, frozenset([1]): 2, frozenset([0, 1]): 3}[values]


def run_stream(j, rev, bad=0):
    """Corrupt whole triplets at the input. Truth is used only for stimuli and scoring."""
    state = 0
    live = set(range(8))
    query, taps = sweep(rev)
    engine = Engine(query)
    rows = []
    for k, drive in enumerate(PATTERNS):
        label = ((drive >> j) ^ (bad >> k)) & 1
        live = {i for i in live if drive >> i & 1 == label}
        p = lesson(word(drive, rev), label)
        tr = simulate(p, state)
        training, _, _ = audit(tr, state)
        state = tr[-1].bits
        tr = engine.run(state)
        require(tr == simulate(query, state), "scalar query disagrees")
        hits, _, _ = audit(tr, state)
        out = outputs(tr, taps)
        require(out == bytes(response(live, x) for x in range(256)), "incorrect response to supplied evidence")
        wrong = [x for x, v in enumerate(out) if v in (1, 2) and v != 1+(x >> j & 1)]
        rows.append({"wrong": len(wrong), "reject": out.count(0), "defer": out.count(3),
                     "right": 256-out.count(0)-out.count(3)-len(wrong), "ask": hits,
                     "teach": training, "first_wrong": wrong[:1], "logical": sorted(live)})
        state = tr[-1].bits
    return rows, state


def streams():
    by_fault = defaultdict(Counter)
    paired = Counter()
    for j in range(8):
        for bad in (0, 1, 2, 4, 8):
            a, b = (run_stream(j, r, bad)[0] for r in (0, 1))
            for x, y in zip(a, b):
                require(all(x[k] == y[k] for k in ("right", "wrong", "reject", "defer", "logical")),
                        "layout changed a faulty transcript")
            paired[sum(x["ask"]+x["teach"]-y["ask"]-y["teach"] for x, y in zip(a, b))] += 1
            for row in a:
                for k in ("right", "wrong", "reject", "defer", "ask", "teach"):
                    by_fault[bad][k] += row[k]
    # Two different valid wires: neither can be distinguished by activity alone here.
    right, _ = run_stream(0, 0)
    false, _ = run_stream(0, 0, 3)
    require(all((x["ask"], x["teach"]) == (y["ask"], y["teach"]) for x, y in zip(right, false)),
            "different per-stage aggregate costs")
    return {"low_first_straight_totals": by_fault, "paired_total_savings": paired,
            "pin0_flip_first": run_stream(0, 0, 1)[0], "pin0_same_cost_wrong": false}


def releases():
    """Infer possible truths from the codebook before looking at the circuit's choice."""
    observed, prefix, possible, eligible = Counter(), Counter(), defaultdict(set), {}
    for i, code in enumerate(VALID):
        require(tuple(x >> i & 1 for x in PATTERNS) == rec.labels(code), "incorrect codebook")
        for a, b, c in product(range(16), repeat=3):
            if (a, b, c).count(code) >= 2:
                possible[a, b].add(i)
    p, ss, early, final = rec.compile_recovery()
    engine = Engine(p)
    for a, b in product(range(16), repeat=2):
        pins = possible[a, b]
        tr = engine.run(inputs=rec.inputs(p, ss, (a, b, 0)))
        emitted = rec.pick(tr, early)
        eligible[a, b] = emitted
        prefix[len(pins)] += 1
        require(pins == {j for j, code in enumerate(VALID) if code in (a, b)}, "feasibility disagreement")
        if pins and emitted:
            require(pins == {emitted.bit_length()-1} and count(emitted) == 1, "bad early release")
    for i, code in enumerate(VALID):
        for a, b, c in product(range(16), repeat=3):
            if (a, b, c).count(code) < 2:
                continue
            tr = engine.run(inputs=rec.inputs(p, ss, (a, b, c)))
            require(rec.pick(tr, early) == eligible[a, b], "checkpoint depended on later evidence")
            require(rec.pick(tr, final) == 255 ^ (1 << i), "final exclusion error")
            require(255 ^ record(8, tr[-1].bits >> rec.FINAL, 0) == 1 << i, "wrong fresh bank")
            rec.locked(tr, ss)
            if eligible[a, b]:
                observed["released"] += 1
            elif len(possible[a, b]) == 1:
                observed["forced_but_withheld"] += 1
            else:
                observed["ambiguous"] += 1
    return {"prefixes_by_possible_truths": prefix, "in_budget": observed}


def storage():
    fields, groups = Counter(), defaultdict(set)
    for samples in product(tuple(product((0, 1), repeat=3)), repeat=4):
        p, _ = fixture.fixture(samples)
        tr = simulate(p)
        state = tr[-1].bits
        code = sum(int(sum(g) >= 2) << k for k, g in enumerate(samples))
        fields[state] += 1
        groups[code].add((state, sum(count(s.active) for s in tr),
                          sum(tr[w.tick].active >> w.site & 1 for w in p.links)))
    require(all(len(v) == 1 for v in groups.values()), "raw sequence changed state or counts")
    trials = Counter()
    for j, rev in product(range(8), (False, True)):
        _, state = run_stream(j, rev)
        q, taps = sweep(rev)
        normal = simulate(q, state)
        mask = sum(1 << (5*k) for k in range(8))
        for name, substitute in (("erase_records", state & ~mask), ("erase_working", state & ~(mask << 1))):
            tr = simulate(q, substitute)
            statuses = outputs(tr, taps)
            trials[name+"_defer"] += statuses.count(3)
            trials[name+"_decisions"] += statuses.count(1)+statuses.count(2)
            if name == "erase_records":
                require(all(a.active == b.active and a.pending == b.pending and
                            (a.bits ^ b.bits) == (state ^ substitute) for a, b in zip(normal, tr)),
                        "erased record affected query")
                require(statuses == outputs(normal, taps), "erased record changed answer")
            else:
                require(statuses == bytes(response(range(8), x) for x in range(256)), "unexpected working reset")
    return {"raw_inputs": sum(fields.values()), "distinct_drained_fields": len(fields),
            "histories_per_field": sorted(fields.values()), "substitutions": trials}


def failures():
    """Remove each single timed copy in isolation, including ordinarily idle slots."""
    p, ss, early, final = rec.compile_recovery()
    kinds = defaultdict(Counter)
    examples = {}
    for pin, code in enumerate(VALID):
        drives = rec.inputs(p, ss, (code,)*3)
        intact = Engine(p).run(inputs=drives)
        for i, w in enumerate(p.links):
            group = ("local" if w.dest < rec.VOTE else "write" if w.dest >= rec.FINAL else
                     "checkpoint" if w.later < ss[2] else "vote")
            row = kinds[group]
            row["tested"] += 1
            program = Program(p.boards, drives, p.links[:i]+p.links[i+1:])
            try:
                tr = Engine(program).run()
            except ValueError as exc:
                require(str(exc) in ("occupied injection", "undrained"), "unexpected circuit error")
                row[str(exc)] += 1
                continue
            rec.locked(tr, ss)
            if not intact[w.tick].active >> w.site & 1:
                require(tr == intact, "deleting a silent copy affected the field")
                row["silent"] += 1
                continue
            a = rec.pick(tr, early)
            live = 255 ^ record(8, tr[-1].bits >> rec.FINAL, 0)
            require(live == 255 ^ record(8, tr[-1].bits >> rec.FINAL, 1), "fresh bank diverged")
            old = 0
            records = sum(1 << (j*5+k) for k in rec.BANKS for j in range(8))
            freeze = True
            for step in tr:
                freeze &= not (old & step.active & records)
                old = step.bits
            outcome = ("reject" if not live else "wrong" if not live & (1 << pin) else
                       "ambiguous" if count(live) > 1 else "correct")
            row[outcome] += 1
            row["early_hold"] += not a
            row["early_incorrect"] += bool(a and a != 1 << pin)
            row["record_reactivation"] += not freeze
            if not freeze:
                row["same_final_field"] += tr[-1].bits == intact[-1].bits
                row["same_record_field"] += not ((tr[-1].bits ^ intact[-1].bits) & records)
                row["same_votes_and_final_field"] += (tr[-1].bits == intact[-1].bits and a == 1 << pin
                                                      and rec.pick(tr, final) == 255 ^ (1 << pin))
            row["voter_not_restored"] += any(tr[t+6].bits >> rec.VOTE & 4095 for t, _ in early+final)
            key = f"{group}_{outcome}"
            if key not in examples:
                require(tr == simulate(program), "scalar cut replay")
                examples[key] = [pin, i, list(w), a, live]
    return {"by_destination": kinds, "examples_pin_index_wire_early_live": examples}


def hidden_write():
    p, ss, early, final = rec.compile_recovery()
    drives = rec.inputs(p, ss, (8, 8, 8))
    require(p.links[360] == (75, 39, 76, 36), "changed cut site")
    intact = simulate(Program(p.boards, drives, p.links).check())
    cut = Program(p.boards, drives, p.links[:360]+p.links[361:]).check()
    mutant = simulate(cut)
    require(mutant == Engine(cut).run(), "scalar witness mismatch")
    rec.locked(mutant, ss)
    require(intact[-1] == mutant[-1] and rec.pick(intact, early) == rec.pick(mutant, early) == 1 and
            rec.pick(intact, final) == rec.pick(mutant, final) == 254, "visible fault")
    visits = [[i for i, t in enumerate(trace) if t.active >> 35 & 1] for trace in (intact, mutant)]
    changed = [i for i, (a, b) in enumerate(zip(intact, mutant)) if a != b]
    require(visits == [[25], [25, 91, 130]], "wrong witness")
    return {"record35": visits, "last_changed_step": max(changed), "same_final_state": True}


def swapped_writes():
    """One transposition of two final destinations; both wires still exist."""
    p, ss, early, final = rec.compile_recovery()
    q, taps = rec.final_reader(p)
    tally = Counter()
    for x, y in combinations(range(8), 2):
        a, b = rec.FINAL+5*x, rec.FINAL+5*y
        links = tuple(w._replace(dest={a: b, b: a}.get(w.dest, w.dest)) for w in p.links)
        altered = Engine(Program(p.boards, p.base, links))
        for j, code in enumerate(VALID):
            tr = altered.run(inputs=rec.inputs(p, ss, (code,)*3))
            rec.locked(tr, ss)
            audit(tr, banks=rec.BANKS)
            require(rec.pick(tr, early) == 1 << j and rec.pick(tr, final) == 255 ^ (1 << j), "unexpected vote")
            last = tr[-1].bits
            live = 255 ^ record(8, last >> rec.FINAL, 0)
            require(count(live) == 1, "not a singleton")
            tally["correct" if live == 1 << j else "wrong"] += 1
            if live != 1 << j:
                qr = q.run(last)
                require(qr == simulate(q.program, last), "scalar query mismatch")
                require(not any(s.active & ((1 << rec.FINAL)-1) for s in qr), "retired bank visited")
                out = outputs(qr, taps)
                require(set(out) == {1, 2}, "unexpected nondecision")
                tally["wrong_responses"] += sum(v != 1+(u >> j & 1) for u, v in enumerate(out))
    return tally


def main():
    data = {"frozen_files": source_check(), "streams": streams(), "release": releases(),
            "storage": storage(), "cut": failures(), "transposition": swapped_writes(),
            "hidden": hidden_write()}
    print(json.dumps(data, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
