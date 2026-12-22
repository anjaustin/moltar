"""Passive comparison of candidate endings on fresh questions. See COMPLETION.md."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from report import read_free
from study import HERE, collect, sha


FAMILIES = (
    ("Rack", "shirts", 3, "striped", "plain", "packs", "hangers", (18, 31)),
    ("Display", "bottles", 6, "green", "clear", "crates", "labels", (22, 37)),
    ("Cabinet", "plates", 5, "oval", "round", "boxes", "shelves", (24, 41)),
)
POLICIES = ("full", "first", "stop_in_five", "scope")
TASKS = ("direct", "two_part", "missing", "conflict", "date", "conversion", "correction")


def cases():
    rows = []
    for name, unit, left, a, b, pack, other, values in FAMILIES:
        question = f"How many {unit} does the {name} have?"

        def add(task, docs, query=question):
            rows.append(dict(task=task, family=dict(subject=name), question=query, docs=docs))

        def evidence(n):
            return f"The {name} combines {left} {a} {unit} with {n} {b} {unit}."

        for total in values:
            for distraction in (total - 2, total + 2):
                docs = [evidence(total - left), f"The inventory lists {distraction} {other}."]
                add("direct", docs)
                add("two_part", docs, f"{question[:-1]}, and how many are {b}?")
        low, high = values
        add("missing", [evidence("some"), f"The inventory lists {low - 2} {other}."])
        add("conflict", [f"The {name} has {n} {unit} in total." for n in values])
        add("date", [f"On Monday the {name} had {low} {unit}.",
                     f"On Tuesday {left} {unit} were removed from the {name}."],
            f"How many {unit} did the {name} have after Tuesday's removal?")
        add("conversion", [f"The {name} holds {left} {a} {unit} and 4 {pack} of {b} {unit}.",
                           f"Each of the 4 {pack} contains 3 {b} {unit}."])
        add("correction", [evidence(low - left),
                           f"Correction: the group counts are obsolete. The {name} now has {high} {unit}."])
    return rows


def scope(question, docs, prefix):
    """Require a single count request and one source for both groups."""
    match = re.fullmatch(r"How many ([a-z]+s) does the ([A-Za-z]+) have\?", question)
    if not match or len(docs) != 2:
        return False
    unit, name = match.groups()
    group = rf"\d+ [a-z]+ {unit}"
    for i, text in enumerate(docs):
        if re.fullmatch(rf"The {name} combines {group} with {group}\.", text):
            if re.search(rf"\b({name}|{unit})\b", docs[1-i], re.I):
                return False
            return bool(re.search(rf"\b{name}\b", prefix) and re.search(rf"\b\d+ {unit}\b", prefix))
    return False


def endings(case, trial):
    """Read one selected token at a time, including the possible substitution."""
    row = trial["observed"]
    buf = bytearray()
    length = len(row["ids"]) - row["stop"]
    result = []
    for j in range(length):
        piece = b" contains" if j == row["changed_at"] else bytes.fromhex(row["top"][j][0][2])
        buf.extend(piece)
        boundary = piece.endswith((b".", b"?", b"!"))
        if not boundary and j+1 != length:
            continue
        answer = buf.decode()
        choices = row["top"][j+1] if j+1 < len(row["top"]) else []
        stop = any(t == 7 for t, _, _ in choices)
        result.append(dict(answer=answer, tokens=j+1, stop_in_five=boundary and stop,
                           scope=boundary and scope(case["question"], case["docs"], answer)))
    assert result and result[-1]["answer"] == trial["answer"]
    return result


def batches(folder):
    trials = read_free(folder, verb_cases=cases())
    sheets = []
    sequences = {}
    for key, trial in trials.items():
        i, _ = key
        case = trial["case"]
        sequence = sequences[key] = endings(case, trial)
        for step, item in enumerate(sequence):
            if step == len(sheets):
                sheets.append({})
            digest = hashlib.sha256(item["answer"].encode()).hexdigest()
            item["key"] = f"{i}:{digest}"
            sheets[step][item["key"]] = dict(question=case["question"], docs=case["docs"],
                                             answer=item["answer"], grade=None)
    return trials, sequences, [dict(sorted(s.items())) for s in sheets]


def review(sheets, directory):
    """Check every grade against the exact candidate before using it."""
    grades = {}
    for j, sheet in enumerate(sheets, 1):
        path = directory / f"{j}.json"
        if not path.exists():
            return grades, (j, sheet)
        entries = json.loads(path.read_text())
        assert sheet.keys() == entries.keys()
        for k, entry in entries.items():
            assert dict(entry, grade=None) == sheet[k]
            assert entry["grade"] in ("pass", "wrong", "missing", "ambiguous", "refusal")
            assert k not in grades
            grades[k] = entry["grade"]
    return grades, None


def chosen(seq, policy):
    if policy == "full":
        return seq[-1]
    if policy == "first":
        return seq[0]
    return next((item for item in seq if item[policy]), seq[-1])


def results(trials, sequences, grades):
    records = []
    summary = {}
    for task in TASKS:
        for arm in (0, 1):
            table = {policy: Counter() for policy in POLICIES}
            summary[f"{task}:{arm}"] = table
            for (i, a), seq in sorted(sequences.items()):
                trial = trials[i, a]
                if a != arm or trial["case"]["task"] != task:
                    continue
                record = dict(i=i, arm=arm, task=task, passages=trial["observed"]["passages"],
                              changed_at=trial["observed"]["changed_at"], candidates=seq)
                records.append(record)
                for item in seq:
                    item["grade"] = grades[item["key"]]
                for policy, counts in table.items():
                    item = chosen(seq, policy)
                    record[policy] = seq.index(item)
                    passed = item["grade"] == "pass"
                    complete = seq[-1]["grade"] == "pass"
                    counts[item["grade"]] += 1
                    counts["fixed"] += int(passed and not complete)
                    counts["broken"] += int(complete and not passed)
                    counts["shortened"] += int(item != seq[-1])
                    counts["further_tokens"] += seq[-1]["tokens"] - item["tokens"]
    return dict(summary=summary, records=records)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--reviews", type=Path, required=True)
    args = parser.parse_args()
    if args.bin and args.data:
        inputs = {n: sha(HERE / n) for n in ("completion.py", "COMPLETION.md", "report.py")}
        collect(args, cases())
        assert all(sha(HERE / n) == h for n, h in inputs.items())
        (args.out / "completion-inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    elif args.bin or args.data:
        parser.error("Supply --bin and --data together for collection")
    trials, sequences, sheets = batches(args.out)
    grades, pending = review(sheets, args.reviews)
    if pending:
        j, sheet = pending
        print(f"Review batch {j}: {args.reviews / f'{j}.json'}", file=sys.stderr)
        print(json.dumps(sheet, indent=2))
    else:
        print(json.dumps(results(trials, sequences, grades), indent=2))
