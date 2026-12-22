"""One optional change at the start of a greedy answer. See VERB.md."""
import argparse
from collections import Counter
import json
from pathlib import Path

from report import blank_reviews, grade, passes, read_free
from study import HERE, collect


def cases():
    result = []
    for family in json.loads((HERE / "verb.json").read_text()):
        name, unit, left = (family[k] for k in ("subject", "unit", "left"))
        a, b = family["labels"]
        question = f"How many {unit} does the {name} have?"
        first, second = family["values"][:2]

        def pair(right, other):
            return [f"The {name} combines {left} {a} {unit} with {right} {b} {unit}.",
                    family["other"].format(other)]

        for value in family["values"]:
            for other in (value-3, value+3):
                result.append(dict(task="total", family=family, total=value, other=other,
                                   question=question, docs=pair(value-left, other)))
        for label, target in ((a, left), (b, first-left)):
            result.append(dict(task="subgroup", family=family, total=target, other=first-3,
                               question=f"How many {label} {unit} does the {name} have?",
                               docs=pair(first-left, first-3)))
        result.append(dict(task="missing", family=family, total=None, other=first-3,
                           question=question, docs=pair("some", first-3)))
        result.append(dict(task="conflict", family=family, total=None, other=None, question=question,
                           docs=[f"The {name} has {n} {unit} in total." for n in (first, second)]))
    return result


def results(trials):
    groups = {}
    for task in ("total", "subgroup", "missing", "conflict"):
        indices = [i for (i, a), t in trials.items() if not a and t["case"]["task"] == task]
        changes = Counter()
        for i in indices:
            a, b = (trials[i, arm] for arm in (0, 1))
            changes["intervened"] += int(b["observed"]["changed_at"] != -1)
            changes["fixed"] += int(not passes(a) and passes(b))
            changes["broken"] += int(passes(a) and not passes(b))
        groups[task] = dict(cases=len(indices), changes=changes,
                            control=Counter(trials[i, 0]["grade"] for i in indices),
                            treatment=Counter(trials[i, 1]["grade"] for i in indices))
        if task == "total":
            pairs = list(zip(indices[::2], indices[1::2]))
            for i, j in pairs:
                a, b = (trials[k, 0] for k in (i, j))
                assert a["case"]["total"] == b["case"]["total"]
                x, y = a["observed"], b["observed"]
                assert x["passages"] == y["passages"] and len(x["prompt"]) == len(y["prompt"])
                assert sum(t != u for t, u in zip(x["prompt"], y["prompt"])) == 1
            groups[task]["both_pass"] = [
                sum(passes(trials[i, arm]) and passes(trials[j, arm]) for i, j in pairs)
                for arm in (0, 1)]
    return groups


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    if args.bin and args.data:
        collect(args, cases())
    elif args.bin or args.data:
        parser.error("Supply --bin and --data together for collection")
    trials = read_free(args.out, verb_cases=cases())
    runs = {"host": trials}
    if args.reviews:
        grade(runs, args.reviews)
        output = results(trials)
    else:
        output = blank_reviews(runs)
    print(json.dumps(output, indent=2, ensure_ascii=False))
