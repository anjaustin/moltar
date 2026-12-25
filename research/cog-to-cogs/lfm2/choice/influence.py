"""Measure whether a single draft, including the context failure, can alter the switch.

Keep both candidate lengths and rewards. Each reassignment moves one
teacher report, never duplicates it. Treat all four possible match pairs
as admissible even when only a subset is realizable by text. The table
of possible influence is an upper bound; invariance is conclusive.
"""
from collections import Counter
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_choice as audit


def changes(tape):
    lessons = [r for r in tape if r[5]]
    results = {}
    for name, width in audit.FAMILIES.items():
        records = [(audit.addresses(*r[6:])[name], r[4]) for r in lessons]
        base, choices = audit.census(records, width)
        tally = Counter()
        special = {}
        for r, (cell, side) in zip(lessons, records, strict=True):
            i, *_, u, v = r
            seen = set()
            for j in range(4):
                k = audit.addresses(j & 1, j >> 1, u, v)[name]
                candidate = [z.copy() for z in base]
                candidate[cell][side] -= 1
                candidate[k][side] += 1
                action = [int(b > a) for a, b in candidate]
                seen.add(tuple(action))
                if i == 6734:
                    special[str(j)] = action
            assert tuple(choices) in seen
            tally['observations'] += 1
            tally['possible_change'] += len(seen) > 1
            tally['same_all_four'] += len(seen) == 1
            # A second perturbation changes which reader receives credit,
            # keeping the observation itself intact.
            new = [z.copy() for z in base]
            new[cell][side] -= 1
            new[cell][1-side] += 1
            tally['single_credit_change'] += [int(b > a) for a, b in new] != choices
        # Left has priority on an equal count. Each misattribution changes
        # the difference by two. None means this address has no feedback.
        flips = [None if a+b == 0 else (a-b)//2+1 if a >= b else (b-a+1)//2 for a, b in base]
        results[name] = dict(summary=tally, policy=choices, at_6734=special, flips=flips)
    return results


def known(failed, recovery):
    """Use the 732 original replies and the 13 other recoveries only.

    This analysis deliberately never consults the long draft. It requires
    all controls and all 13 other completed recoveries in their fixed order.
    """
    import learn_choice as run
    import recover
    assert run.sha(failed/'freeze.json') == recover.FAILED
    prompts = {i: p for i, _, _, p in audit.lines(failed/'input')}
    done = {}
    for k, h in enumerate(recover.PARTIAL):
        part = failed/f'worker{k}.jsonl'
        assert run.sha(part) == h
        done.update(audit.lines(part))
    assert len(done) == 732
    missing = [j for j in prompts if j not in done]
    assert missing[0] == 6734
    table = run.src.vocab()
    with (recovery/'steps').open('r') as f:
        for i in list(prompts)[:3] + missing[1:]:
            path = []
            while True:
                j, pos, y, old, end = map(int, next(f).split())
                assert j == i and pos == len(prompts[i])+len(path) and y == old
                assert end == table[y][0]
                path.append(y)
                if end:
                    break
            assert done.setdefault(i, path) == path
    assert len(done) == 745 and 6734 not in done
    train, feedback, _ = run.src.school()
    tape = []
    for record, (pair, _) in zip(feedback, run.src.candidates(train, 'train'), strict=True):
        i = record[0]
        if i in done:
            raw = b''.join(table[t][1] for t in done[i][:-1])
            words = run.src.build.tokens(raw.decode())
            matches = [int(any(words[j:j+len(v)] == v for j in range(len(words)))) for v in pair]
        else:
            assert i == 6734 or not record[5]
            matches = [None, None]
        tape.append([*record, *matches, *map(len, pair)])
    return tape


def other_drafts(failed, recovery):
    tape = known(failed, recovery)
    tape[6734][6:8] = [0, 0]  # reference for enumerating all four substitutions
    return {k: v['at_6734'] for k, v in changes(tape).items()}


def analyze(record, export=False):
    result = changes(audit.lines(record/'train.jsonl'))
    for name, summary in result.items():
        assert summary['policy'] == audit.load(record/'results.json')['report']['controls'][name]['training']['policy']
        print(name, dict(summary['summary']), 'misattributions to flip:', summary['flips'])
    if export:
        with (record/'influence.json').open('x') as f:
            print(json.dumps(result, indent=2, sort_keys=True), file=f)
    assert audit.load(record/'influence.json') == result


if __name__ == '__main__':
    assert __debug__
    if sys.argv[1:2] == ['without']:
        print(other_drafts(*map(Path, sys.argv[2:])))
    elif sys.argv[1:2] == ['record']:
        analyze(Path(sys.argv[2]), True)
    else:
        analyze(HERE/'record')
