"""Launch predetermined trials, capture pulses, then score. No policy or model here."""
from collections import Counter
from hashlib import sha256
from typing import NamedTuple

from circuit import DEPTH, WIRING
from engines import State, bit, boundary, frame, initial

ALL = tuple(range(6))
SWAP = tuple(WIRING.index(tuple((1, 0, 2)[p] for p in perm)) for perm in WIRING)
WIDTH = 8192  # local bit number 512*target + initial grid
COUNT = tuple(bin(i).count("1") for i in range(64))
SPLIT = tuple(bytes(bit(n, k) for n in range(256)) for k in range(8))


def column(k, n):
    """Bit k of the lane index, from 0 to n-1."""
    m = 1 << k
    assert n % (2*m) == 0
    return (((1 << n)-1) // ((1 << (2*m))-1)) * (((1 << m)-1) << m)


def bytes_of(planes, n):
    """Transpose up to eight output planes to one byte per experiment."""
    size = (n+7)//8
    source = [p.to_bytes(size, "little") for p in planes]
    out = bytearray(size*8)
    for k, table in enumerate(SPLIT):
        word = sum(int.from_bytes(x.translate(table), "little") << j for j, x in enumerate(source))
        out[k::8] = word.to_bytes(size, "little")
    return out[:n]


def encode(lines, high):
    """One-hot to binary for the auditor only. Silence is zero."""
    out = [0]*len(lines).bit_length()
    seen = 0
    for j, line in enumerate(lines, 1):
        assert not (line & seen or line & ~high)
        seen |= line
        for i in range(len(out)):
            if bit(j, i):
                out[i] |= line
    return seen, out


def capture(net, v, n, high):
    """Four bytes per observation: actual rule, command+1, assignment mask, radius."""
    obs = tuple(v[p] for p in net.actual)
    fire, commands = encode([v[p] for p in net.command], high)
    radius, depths = encode([v[p] for p in net.first], high)
    assert fire == radius == high ^ v[net.hold] and not fire & ~v[net.wrong]
    which = [v[p] for p in net.possible]
    union = 0
    for mask in which:
        union |= mask
    assert high ^ union == v[net.empty]
    out = bytearray(4*n)
    for j, source in enumerate((obs, commands, which, depths)):
        out[j::4] = bytes_of(source, n)
    return bytes(out), obs, fire


def exchange(plane):
    """A fixed cable from the run with physical ports 0 and 1 interchanged."""
    return sum(((plane >> (WIDTH*w)) & ((1 << WIDTH)-1)) << (WIDTH*j)
               for j, w in enumerate(SWAP))


class Batch(NamedTuple):
    wiring: tuple
    frames: list
    readings: list
    after_open: tuple
    end: State

    def records(self, size=WIDTH):
        for i in range(0, 4*size*len(self.wiring), 4):
            trial = bytearray()
            for row in self.frames:
                trial.extend(row[i:i+4])
                if row[i+1] == 0:
                    break
            assert trial[-3] == 0
            yield bytes(trial)


def launch(net, word, wiring=ALL, mode=1, lesson=False, prior=None, donors=None):
    """The only changes to drives are the initial teacher and task strobe."""
    width = 1 if lesson else WIDTH
    n = width*len(wiring)
    high = (1 << n)-1
    links = boundary(wiring, width)
    if prior is None:
        memory = tuple(x*high for x in initial(net, word).registers)
    else:
        # Fan out the complete end register file, unmodified, to each fresh board.
        # The new-task circuit itself projects and forgets old positions and labels.
        assert mode == 2 and width == WIDTH and len(wiring) == 6
        memory = tuple(sum(bit(x, j)*((1 << width)-1) << (j*width) for j in ALL)
                       for x in prior.registers)
    state = State((0,)*9 if lesson else tuple(column(j, n) for j in range(9)), memory)
    labels = [0]*4 if lesson else [column(j, n) for j in range(9, 13)]
    strobes = labels + [high*int(k == mode) for k in range(3)]
    readings, frames, awake = [], [], high
    while awake:
        donor = None
        if donors is not None:
            donor = tuple(exchange(x) for x in donors[min(len(frames), len(donors)-1)])
        state, v = frame(net, state, high, links, strobes, donor)
        if not frames:
            after_open = state.grid
        strobes = [0]*7
        raw, sensed, fire = capture(net, v, n, high)
        assert not fire & ~awake
        frames.append(raw)
        readings.append(sensed)
        awake = fire
        # Proof bound only: a count decrease or a strictly shorter path per move.
        assert len(frames) <= 1 + (DEPTH+1)*1536
    return Batch(wiring, frames, readings, after_open, state)


def forget(batch):
    """Re-strobing every round makes exactly the measured opening frame repeatable.

    All fields, targets and assignments are present. Compose its actual grid outputs;
    no wiring decision or hypothetical state transition is computed here.
    """
    n = WIDTH*len(batch.wiring)
    low = bytes_of(batch.after_open[:8], n)
    top = bytes_of(batch.after_open[8:], n)
    output = batch.frames[0]
    for start in range(n):
        seen, trial, j = set(), bytearray(), start
        while j not in seen:
            seen.add(j)
            trial.extend(output[4*j:4*j+4])
            if trial[-3] == 0:
                break
            j = (j & ~511) + low[j] + 256*top[j]
        else:
            # Record the first repeated observation, marking a cycle as command 4.
            trial.extend((output[4*j], 4, output[4*j+2], 0))
        yield bytes(trial)


def witness(i, wiring, trial):
    return dict(wiring=wiring[i//WIDTH], start=i % 512, goal=i//512 % 16,
                steps=[list(trial[j:j+4]) for j in range(0, len(trial), 4)])


def score(records, wiring):
    """Score from actual predictions, including final observation of every broken run."""
    statuses, final_sets = Counter(), Counter()
    totals = Counter(cases=0, changes=0, probes=0, max_changes=0, lost_entries=0,
                     cases_with_loss=0, cases_with_error_increase=0,
                     false_unique_ever=0, false_unique_final=0, missing_true_final=0)
    examples = {}
    digest = sha256()
    for i, trial in enumerate(records):
        assert len(trial) % 4 == 0
        digest.update(len(trial).to_bytes(4, "little"))
        digest.update(trial)
        goal = i//512 % 16
        true = 1 << wiring[i//WIDTH]
        actual, end, mask, depth = trial[-4:]
        success = actual == goal
        assert end in (0, 4) and not depth
        status = ("exact" if success else "cycle" if end == 4 else
                  "contradiction" if not mask else "silent")
        statuses[status] += 1
        final_sets[COUNT[mask]] += 1
        cost = len(trial)//4-1
        totals["cases"] += 1
        totals["changes"] += cost
        totals["probes"] += 4*(cost+1)
        totals["max_changes"] = max(cost, totals["max_changes"])
        misses = [y ^ goal for y in trial[::4]]
        assert all(misses[:-1])
        lost = sum(COUNT[b & ~a] for a, b in zip(misses, misses[1:]))
        totals["lost_entries"] += lost
        totals["cases_with_loss"] += int(lost > 0)
        totals["cases_with_error_increase"] += int(any(COUNT[b] > COUNT[a]
                                                        for a, b in zip(misses, misses[1:])))
        wrong = any(COUNT[m] == 1 and m != true for m in trial[2::4])
        totals["false_unique_ever"] += int(wrong)
        totals["false_unique_final"] += int(COUNT[mask] == 1 and mask != true)
        totals["missing_true_final"] += int(not mask & true)
        if not success and status not in examples:
            examples[status] = witness(i, wiring, trial)
        if wrong and "false_unique" not in examples:
            examples["false_unique"] = witness(i, wiring, trial)
    assert totals["cases"] == WIDTH*len(wiring)
    return dict(totals=totals, status=statuses, final_assignments=final_sets,
                traces_sha256=digest.hexdigest(), witnesses=examples)


def paired(new, wiring, baseline, baseline_wiring):
    """Count every comparison. Never credit a failure as a saving."""
    counts = Counter(cheaper=0, equal=0, dearer=0, unsolved=0, saved=0, extra=0)
    loss = None
    for i, t in enumerate(new):
        w = wiring[i//WIDTH]
        j = baseline_wiring.index(w)*WIDTH + i % WIDTH
        old = baseline[j]
        goal = i//512 % 16
        if t[-4] != goal or old[-4] != goal:
            counts["unsolved"] += 1
            continue
        delta = (len(old)-len(t))//4
        counts["cheaper" if delta > 0 else "dearer" if delta < 0 else "equal"] += 1
        counts["saved"] += max(delta, 0)
        counts["extra"] += max(-delta, 0)
        if delta < 0 and loss is None:
            loss = dict(prior=witness(i, wiring, t), fresh=witness(j, baseline_wiring, old))
    return dict(counts=counts, loss=loss)
