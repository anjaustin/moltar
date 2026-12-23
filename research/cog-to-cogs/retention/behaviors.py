"""Which continuations are determined by a finite set of binary lessons?"""
from collections import Counter, deque
from functools import lru_cache
from itertools import product

PORTS = range(4)
SINGLE = tuple((x,) for x in PORTS)
SHORT = SINGLE + tuple(product(PORTS, repeat=2))
GAP = ((0, 2, 3), (1, 2, 3))
NAMES = ("red", "blue", "lights", "sometimes")


def text(prefix):
    return " ".join(NAMES[x] for x in prefix)


def latest(blue):
    """A stipulation for new prompts: each color replaces the previous one."""
    colors = (1-blue, blue)
    return (colors + (0, 0), colors + (1, 1))


@lru_cache(None)
def rows(table):
    return tuple(tuple((table >> (4*s+x)) & 1 for x in PORTS) for s in (0, 1))


def answer(machine, prefix, outputs=(0, 1)):
    state = 0
    for x in prefix:
        state = machine[state][x]
    return outputs[state]


def signature(machine, prompts, outputs=(0, 1)):
    return sum(answer(machine, p, outputs) << j for j, p in enumerate(prompts))


def separate(a, b, outputs=(0, 1)):
    """Shortest word on which binary-state teacher a and machine b disagree."""
    queue = deque([(0, 0, ())])
    seen = set()
    while queue:
        s, t, word = queue.popleft()
        if (s, t) in seen:
            continue
        seen.add((s, t))
        if s != outputs[t]:
            return word
        for x in PORTS:
            queue.append((a[s][x], b[t][x], word+(x,)))
    return None


def canonical(machine, outputs):
    """Merge states with identical futures; name reachable classes by first visit."""
    groups = outputs
    while True:
        ids = {}
        new = []
        for i, row in enumerate(machine):
            key = (groups[i], tuple(groups[t] for t in row))
            new.append(ids.setdefault(key, len(ids)))
        if groups == tuple(new):
            break
        groups = tuple(new)
    todo = [groups[0]]
    result = []
    for group in todo:
        s = groups.index(group)
        moves = []
        for t in machine[s]:
            if groups[t] not in todo:
                todo.append(groups[t])
            moves.append(todo.index(groups[t]))
        result.append((outputs[s], tuple(moves)))
    return tuple(result)


def classes():
    groups = {}
    for table in range(256):
        machine = rows(table)
        groups.setdefault(canonical(machine, (0, 1)), []).append(table)
    return tuple(tuple(v) for v in groups.values())


def witnesses(masks, n):
    """Is each question necessary? Find two signatures differing there alone."""
    found = []
    for i in range(n):
        if any((mask ^ (1 << i)) in masks for mask in masks):
            found.append(i)
    return found


def identify(groups):
    masks = {signature(rows(g[0]), SHORT) for g in groups}
    assert len(masks) == len(groups)
    reversible = set()
    for g in groups:
        for t in g:
            # The reachable nontrivial states must stay distinct under each word.
            if all(u != v for u, v in zip(*rows(t))):
                reversible.add(g)
    return dict(tables=sum(map(len, groups)), behaviors=len(groups),
                class_sizes=Counter(map(len, groups)), bare=len(reversible),
                fixed_signatures=len(masks),
                indispensable_fixed_indices=witnesses(masks, len(SHORT)),
                binary_decision_lower_bound=(len(groups)-1).bit_length())


def gap_options(teacher):
    labels = signature(teacher, GAP)
    candidates = [rows(i) for i in range(256) if signature(rows(i), GAP) == labels]
    # A gap prefix with answer 1 supplies a known predecessor for new probes.
    high = next(p for p in GAP if answer(teacher, p))
    probes = tuple(high + (x,) for x in PORTS)
    replies = {signature(m, probes) for m in candidates}
    consistent = [m for m in candidates if signature(m, probes) == signature(teacher, probes)]
    # Requiring the right state immediately after each color, and closure
    # under both fillers, covers every finite string of intervening fillers.
    single = [m for m in candidates if m[0][:2] == teacher[0][:2] and
              m[0][2:] == (0, 0) and m[1][2:] == (1, 1)]
    parity = next(m for m in single if all(a != b for a, b in zip(*m)))
    return dict(compatible=len(candidates), all_one_color=len(single),
                all_prompts=sum(separate(teacher, m) is None for m in candidates),
                parity_counterexample=text(separate(teacher, parity)),
                probe_stem=text(high), distinct_probe_replies=len(replies),
                compatible_after_probes=len(consistent))


def expanded():
    """All labeled three-state teachers fitting one latest-color curriculum."""
    teacher = latest(1)
    short = signature(teacher, SHORT)
    triples = tuple(product(PORTS, repeat=3))
    extra = tuple(p for p in triples if p[0] == 1)
    truth = signature(teacher, extra)
    named, keep = 0, {}
    for bit in (0, 1):
        outputs = (0, 1, bit)
        for entries in product(range(3), repeat=12):
            named += 1
            if any(outputs[entries[x]] != teacher[0][x] for x in PORTS):
                continue
            machine = (entries[:4], entries[4:8], entries[8:])
            if signature(machine, SHORT, outputs) != short:
                continue
            key = canonical(machine, outputs)
            if key not in keep:
                keep[key] = [machine, outputs, 0]
            keep[key][2] += 1
    distances, gap, replies = Counter(), Counter(), set()
    fit_extra, forced, example = 0, set(), None
    for machine, outputs, count in keep.values():
        first = separate(teacher, machine, outputs)
        distances["identical" if first is None else str(len(first))] += 1
        answers = "".join(str(answer(machine, p, outputs)) for p in GAP)
        gap[answers] += 1
        reply = signature(machine, extra, outputs)
        replies.add(reply)
        if reply == truth:
            fit_extra += 1
        failures = [p for p in triples if answer(machine, p, outputs) != answer(teacher, p)]
        if len(failures) == 1:
            forced.add(text(failures[0]))
            if failures[0] == GAP[1]:
                example = dict(rows=machine, outputs=outputs, named_copies=count)
    return dict(named=named, named_fitting=sum(v[2] for v in keep.values()),
                behaviors=len(keep), first_difference=distances, gap_answers=gap,
                fit_extra=fit_extra, distinct_extra_replies=len(replies),
                sole_differences_at_length_three=sorted(forced), example=example)
