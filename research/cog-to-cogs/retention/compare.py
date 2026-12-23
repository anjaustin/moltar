"""Run the frozen learning comparison and export deterministic counts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import behaviors as b
import switches


def check():
    for row in (HERE/"inputs.sha256").read_text().splitlines():
        digest, name = row.split()
        if sha256((HERE/name).read_bytes()).hexdigest() != digest:
            raise ValueError("changed input: " + name)
    sys.path.insert(0, str(HERE.parent/"generation"))
    from language import corpus
    old = json.loads((HERE.parent/"generation/language.json").read_bytes())
    for entry in old["gap"].values():
        assert (entry["fits"], entry["exact_distributions"]) == (1440, 0)
    for reverse in (False, True):
        teacher = b.latest(int(not reverse))
        assert corpus(reverse, True) == tuple(b.text(p)+" "+("flash", "glow")[b.answer(teacher, p)]
                                              for p in b.GAP)


def lessons(teacher, prompts):
    """One continuous stream. Only terminal tokens receive a binary label."""
    stream = []
    for p in prompts:
        stream.append((None, None))
        stream.extend((x, None) for x in p[:-1])
        stream.append((p[-1], b.answer(teacher, p)))
    return stream


def train(steps, stream, mode="intact", table=0, literal=False):
    state = 0
    if literal:
        observed = switches.continuous(stream, mode, switches.field(table, state))
    for j, (x, y) in enumerate(stream):
        table, state = steps[mode, table, state, x, y]
        if literal:
            assert observed[j] == (table, state)
    return table


def predictor(steps, table, mode):
    return tuple(tuple(steps[mode, table, s, x, None][1] for x in b.PORTS) for s in (0, 1))


def curriculum(steps, groups, order, fit, test):
    success, n_short, losses, lengths = set(), 0, 0, Counter()
    witness = None
    for group in groups:
        teacher = b.rows(group[0])
        if order == "adaptive":
            # The external scheduler sees only the four replies already given.
            stream = lessons(teacher, b.SINGLE)
            high = next((x for x, y in stream if y == 1), None)
            if high is not None:
                stream += lessons(teacher, ((high, x) for x in b.PORTS))
        else:
            stream = lessons(teacher, b.SHORT[::-1] if order == "reverse" else b.SHORT)
        lengths[sum(y is not None for x, y in stream)] += 1
        learned = train(steps, stream, fit, literal=(order == "fixed" and fit == test == "intact"))
        machine = predictor(steps, learned, test)
        mismatch = b.signature(teacher, b.SHORT) ^ b.signature(machine, b.SHORT)
        n_short += mismatch == 0
        losses += bin(mismatch).count("1")
        first = b.separate(teacher, machine)
        if first is None:
            success.add(group)
        elif witness is None:
            witness = dict(teacher=group[0], learned=learned, word=b.text(first),
                           target=b.answer(teacher, first), predicted=b.answer(machine, first))
    return dict(behaviors=len(groups), exact=len(success),
                tables_exact=sum(map(len, success)), all_short=n_short, short_errors=losses,
                questions=lengths, witness=witness)


def repeat_gap(steps, teacher):
    stream = lessons(teacher, b.GAP)
    seen, trace, table = {}, [], 0
    while table not in seen:
        seen[table] = len(trace)
        table = train(steps, stream, table=table)
        outputs = [b.answer(predictor(steps, table, "intact"), p) for p in b.GAP]
        trace.append(dict(table=table, answers=outputs))
    return dict(after_pass=trace, cycle_start=seen[table], period=len(trace)-seen[table])


def changes(steps, reverse):
    """Start at the actual old table, even for observationally identical tables."""
    prompts = b.SHORT[::-1] if reverse else b.SHORT
    masks = [b.signature(b.rows(i), b.SHORT) for i in range(256)]
    exact = before = gained = lost = regressions = old_after = 0
    for goal in range(256):
        stream = lessons(b.rows(goal), prompts)
        for old, prior in enumerate(masks):
            after = masks[train(steps, stream, table=old)]
            miss, error = prior ^ masks[goal], after ^ masks[goal]
            before += miss == 0
            exact += error == 0
            old_after += after == prior
            gained += bin(miss & ~error).count("1")
            lost += bin(error & ~miss).count("1")
            regressions += bool(error & ~miss)
    return dict(ordered_table_pairs=len(masks)**2, exact_before=before, exact_after=exact,
                same_behavior_as_old=old_after, short_choices=len(masks)**2*len(prompts),
                gained=gained, lost=lost, pairs_with_losses=regressions)


def analyze():
    check()
    steps = switches.certify()
    groups = b.classes()
    runs = {mode: curriculum(steps, groups, "fixed", mode, mode) for mode in switches.MODES}
    runs["cut_after_fit"] = curriculum(steps, groups, "fixed", "intact", "no_clear")
    for order in ("adaptive", "reverse"):
        runs[order] = curriculum(steps, groups, order, "intact", "intact")
    gap = {}
    for blue in (0, 1):
        teacher = b.latest(blue)
        gap["ordinary" if blue else "exchanged"] = dict(
            evidence=b.gap_options(teacher), terminal_updates=repeat_gap(steps, teacher))
    return dict(one_return=switches.one_return(), learning_circuit=switches.inventory(),
                frames_checked=len(steps), class_check=b.identify(groups), gap=gap,
                from_blank=runs, changes=dict(fixed=changes(steps, False),
                                             reverse=changes(steps, True)),
                third_state=b.expanded())


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        sys.exit("usage: python3 -IBS compare.py")
    print(json.dumps(analyze(), sort_keys=True, indent=2))
