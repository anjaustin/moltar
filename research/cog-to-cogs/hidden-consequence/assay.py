"""Generate the locked observations, run the two learners and grade the census."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RETENTION = ROOT / "research/cog-to-cogs/retention"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check():
    if not __debug__ or not sys.flags.isolated or not sys.flags.no_site:
        sys.exit("Use python3 -IBS assay.py with assertions enabled")
    lock = json.loads((HERE/"lock.json").read_bytes())
    for name, want in lock["inputs"].items():
        if digest(ROOT/name) != want:
            sys.exit("Changed input: " + name)
    if digest(Path(sys.executable)) != lock["interpreters"].get(sys.version.split()[0]):
        sys.exit("Unregistered interpreter")


check()
sys.path[:0] = [str(HERE), str(RETENTION)]
import behaviors as b
import switches
import predict as p
from pulse import ones, unpack
from grade import difference, primary_scores


def canonical(machine, outputs):
    """Five bytes per reachable class: answer then four destinations, start first."""
    return bytes(v for y, row in b.canonical(machine, outputs) for v in (y, *row))


def enumerate_teachers():
    counts = Counter()
    for row in product(range(3), repeat=12):
        machine = row[:4], row[4:8], row[8:]
        for extra in (0, 1):
            counts[canonical(machine, (0, 1, extra))] += 1
    return counts


def answer(key, word):
    i = 0
    for x in word:
        i = 5*key[i+1+x]
    return key[i]


def reply(key):
    return tuple(answer(key, w) for w in p.WORDS)


def stimulus(batch):
    """Host teacher only. Each byte lane is an independent set of 340 lessons."""
    high = ones(len(batch))
    def mask(offset, value):
        return int.from_bytes(bytes(offset < len(k) and k[offset] == value
                                    for k in batch), "little")
    transitions = [[tuple(mask(5*s+x+1, d) for s in range(3))
                    for d in range(3)] for x in p.PORTS]
    y1, y2 = mask(5, 1), mask(10, 1)
    nodes = {(): (high, 0, 0)}
    labels = []
    for w in p.WORDS:
        a, b1, c = nodes[w[:-1]]
        r, s, t = nodes[w] = tuple((a & i) | (b1 & j) | (c & k)
                                    for i, j, k in transitions[w[-1]])
        assert r | s | t == high and not ((r & s) | (s & t) | (t & r))
        labels.append((s & y1) | (t & y2))
    return labels


def census(keys, panel):
    circuit = p.learner()
    by_size, passed, selectors = Counter(), Counter(), Counter()
    evidence = hashlib.sha256()
    first_failure, selected = None, {}
    for i in range(0, len(keys), 2048):
        group = keys[i:i+2048]
        labels = stimulus(group)
        outputs = circuit.run(labels, ones(len(group)))
        for j, (key, result) in enumerate(zip(group, unpack(outputs, len(group)))):
            table, probes = result & 0xffffffff, result >> 32
            n = len(key)//5
            by_size[n] += 1
            selectors[format(probes, "02x")] += 1
            error = difference(key, table)
            if error is None:
                passed[n] += 1
            elif first_failure is None:
                first_failure = dict(machine=key.hex(), word=error, table=table)
            evidence.update(bytes([n])+key+result.to_bytes(5, "little"))
            if key in panel or j in (0, len(group)-1):
                assert tuple((x >> (8*j)) & 255 for x in labels) == reply(key)
            if key in panel:
                selected[key] = result
    assert len(selected) == len(panel)
    return dict(by_minimal_states=dict(by_size), exact_by_states=dict(passed),
                behaviors=len(keys), exact=sum(passed.values()), first_failure=first_failure,
                selected_masks=dict(selectors), fit_sha256=evidence.hexdigest()), selected


def original(steps, labels):
    table = s = 0
    for w, y in zip(p.WORDS, labels):
        table, s = steps["intact", table, s, None, None]
        for x in w[:-1]:
            table, s = steps["intact", table, s, x, None]
        table, s = steps["intact", table, s, w[-1], y]
    # Same low-bit address representation as the new reader, with d always 0.
    expanded = sum(steps["intact", table, q, x, None][1] << (8*q+2*x)
                   for q in (0, 1) for x in p.PORTS)
    return expanded


def evidence_depth(panel, labels):
    report = {}
    for n, end in ((2, 20), (3, 84), (4, 340)):
        groups = {}
        for k in panel:
            groups.setdefault(labels[k][:end], []).append(k)
        sizes = Counter(map(len, groups.values()))
        report[n] = dict(groups=len(groups), singleton_behaviors=sizes[1],
                         group_sizes=dict(sizes))
        if n == 3:
            collision = next((g[:2] for g in groups.values() if len(g) > 1), None)
            if collision:
                a, b1 = collision
                w = next(w for w in p.WORDS if answer(a, w) != answer(b1, w))
                report[n]["collision"] = dict(keys=[a.hex(), b1.hex()], word=w,
                                               answers=[answer(k, w) for k in collision])
    return report


def boundary():
    def ring(n):
        return bytes(v for s in range(n)
                     for v in (int(s == 2), (s+1) % n, s, s, s))
    teachers = ring(3), ring(4)
    inputs = [reply(k) for k in teachers]
    assert inputs[0] == inputs[1]
    fits = [p.number(p.learner().run(labels)) for labels in inputs]
    assert fits[0] == fits[1]
    test = (0,)*5
    run = p.connected(inputs[0], [(x, False) for x in test])
    assert run["table"] == fits[0] & 0xffffffff
    return dict(equal_lessons=len(inputs[0]), test=test, truth=[answer(k, test) for k in teachers],
                prediction=[run["states"][-1] & 1]*2, literal=run)


def example(key, labels, fit, old):
    left, right = (1,)*6, (1, 2, 1, 1, 1, 1)
    commands = []
    for flip in (False, True):
        for stem in (left, right):
            commands += [(None, False)] + [(x, False) for x in stem] + [(3, flip)]
    literal = p.connected(labels, commands)
    assert literal["table"] == fit & 0xffffffff
    cut = p.connected(labels, commands[:16], cut=True)
    stream = []
    for w, y in zip(p.WORDS, labels):
        stream.extend([(None, None), *((x, None) for x in w[:-1]), (w[-1], y)])
    stream += [(x, None) for x, flip in commands[:16]]
    history = switches.continuous(stream)
    old_table, _ = history[-1]
    assert old == sum(((old_table >> j) & 1) << (2*j) for j in range(8))
    return dict(key=key.hex(), selector=fit >> 32, original_table=old_table,
                histories=[left, right], event=3,
                target=[[answer(key, (w+(3,))[:i]) for i in range(1, 8)] for w in (left, right)],
                original_states=[s for t, s in history[-16:]], connected=literal, cut=cut)


def run():
    previous = json.loads((RETENTION/"results.json").read_bytes())["third_state"]
    all_counts = enumerate_teachers()
    keys = sorted(all_counts)
    latest = canonical(b.latest(1), (0, 1))
    short = reply(latest)[:20]
    panel = [k for k in keys if all(answer(k, w) == y for w, y in zip(b.SHORT, short))]
    assert (sum(all_counts.values()), sum(all_counts[k] for k in panel), len(panel)) == (
        previous["named"], previous["named_fitting"], previous["behaviors"])
    labels = {k: reply(k) for k in panel}
    evidence = evidence_depth(panel, labels)
    old_frames, reader_frames = switches.certify(), p.check_reader()
    wide, fits = census(keys, set(panel))
    old = {k: original(old_frames, labels[k]) for k in panel}
    records = {k.hex(): [fits[k], old[k]] for k in panel}
    score = primary_scores(panel, labels, fits, old, latest)
    historic = previous["example"]
    key = canonical(tuple(map(tuple, historic["rows"])), tuple(historic["outputs"]))
    example_run = example(key, labels[key], fits[key], old[key])
    simple = p.connected(labels[latest], [(x, False) for x in (0, 1, 2, 3, 3)])
    assert simple["table"] == fits[latest] & 0xffffffff
    return dict(lock_sha256=digest(HERE/"lock.json"), named=sum(all_counts.values()),
                named_in_panel=sum(all_counts[k] for k in panel), evidence=evidence,
                wide=wide, primary=score, example=example_run, outside=boundary(),
                hardware=dict(training=p.learner().size(), latest_literal=simple,
                              reader=dict(sites=p.N, ticks=p.TICKS, copies=len(p.frame(0).links),
                                          tested_frames=reader_frames),
                              original=dict(**switches.inventory(), tested_frames=len(old_frames))),
                records=records)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -IBS assay.py")
    print(json.dumps(run(), indent=2, sort_keys=True))
