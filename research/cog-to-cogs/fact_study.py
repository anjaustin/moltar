"""Freeze, collect, review and analyse the requested-facts experiment."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

import completion
import facts
from report import read_free
from study import HERE, collect, sha


# The last family supplies the groups in separate passages. No family name,
# case type, slot list or reference grade is passed to the verifier.
FAMILIES = (
    ("Tray", "cups", "red", "blue", 4, (13, 27), "spoons"),
    ("Shelf", "books", "black", "white", 6, (17, 28), "bookmarks"),
    ("Garden", "roses", "pink", "yellow", 3, (16, 29), "benches"),
    ("Basket", "apples", "green", "red", 5, (14, 26), "oranges"),
)
POLICIES = ("full", "first", "stop_in_five", "scope", "coverage", "checked")
INPUTS = ("FACTS.md", "facts.py", "fact_study.py", "completion.py", "study.py", "report.py", "trace.c")


def cases():
    rows = []
    for name, unit, a, b, left, amounts, other in FAMILIES:
        transfer = name == FAMILIES[-1][0]
        direct = f"How many {unit} does the {name} have?"

        def add(task, docs, question=direct, slots=("total",)):
            rows.append(dict(task=task, family=dict(subject=name), transfer=transfer,
                             docs=docs, question=question, slots=list(slots)))

        def groups(right):
            return f"The {name} combines {left} {a} {unit} with {right} {b} {unit}."

        for j, right in enumerate(amounts):
            distractor = f"The inventory lists {right+left+(-2 if not j else 2)} {other}."
            docs = [groups(right), distractor]
            if transfer:
                docs = [f"The {name} has {left} {a} {unit}.",
                        f"The {name} also has {right} {b} {unit}. {distractor}"]
            label = (b, a)[j]
            add("direct", docs)
            add("subgroup", docs, f"How many {label} {unit} does the {name} have?", (label,))
            add("total_first", docs, f"{direct[:-1]}, and how many are {label}?", ("total", label))
            add("group_first", docs, f"How many {label} {unit} does the {name} have, "
                f"and how many {unit} are there in all?", ("total", label))
        low, high = (left + n for n in amounts)
        missing = [groups("some"), f"The inventory lists {low+2} {other}."]
        add("missing", missing)
        add("partial", missing, f"{direct[:-1]}, and how many are {a}?", ("total", a))
        add("conflict", [f"The {name} has {n} {unit} in total." for n in (low, high)])
        add("date", [f"On Monday the {name} had {high} {unit}.",
                     f"On Tuesday {left} {unit} were removed from the {name}."],
            f"{direct[:-1]} after Tuesday's removal?")
        add("correction", [groups(amounts[0]),
                           f"Correction: the previous counts are obsolete. The {name} now has {high} {unit}."])
        add("mixed", [f"The {name} holds only {left} {a} {unit} and {amounts[0]} {other}.",
                      f"The inventory lists {amounts[0]} {other}."])
    return rows


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, ensure_ascii=False)
        out.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def freeze(root):
    root.mkdir(mode=0o700, parents=True)
    (root / "reviews").mkdir()
    rows = cases()
    assert len(rows) == len({(c["question"], *c["docs"]) for c in rows}) == 56
    for c in rows:
        for docs in (c["docs"], c["docs"][::-1]):
            assert list(facts.parse(c["question"], docs).requested) == c["slots"]
    save(root / "freeze.json", dict(utc=now(), cases=rows, inputs={n: sha(HERE / n) for n in INPUTS}))


def check_freeze(root):
    stamp = json.loads((root / "freeze.json").read_text())
    assert stamp["cases"] == cases()
    assert stamp["inputs"] == {n: sha(HERE / n) for n in INPUTS}
    return stamp


def candidates(folder):
    trials = read_free(folder, verb_cases=cases())
    sheets, sequences = [], {}
    for key, trial in trials.items():
        case = trial["case"]
        seq = sequences[key] = completion.endings(case, trial)
        for j, item in enumerate(seq):
            if j == len(sheets):
                sheets.append({})
            answer = item["answer"]
            digest = hashlib.sha256(answer.encode()).hexdigest()
            item["key"] = f"{key[0]}:{digest}"
            sheets[j][item["key"]] = dict(question=case["question"], docs=case["docs"],
                                          slots=case["slots"], answer=answer, marks=None)
    return trials, sequences, [dict(sorted(s.items())) for s in sheets]


def reviews(root, sheets, lock=False):
    """A missing lock blocks access to later batches through this command."""
    result = {}
    previous = root / "freeze.json"
    for j, sheet in enumerate(sheets, 1):
        path = root / "reviews" / f"{j}.json"
        seal = path.with_suffix(".lock")
        if not path.exists():
            assert not seal.exists()
            save(path, sheet)
            print("Review", path, len(sheet), "entries")
            return None
        data = json.loads(path.read_text())
        assert data.keys() == sheet.keys()
        for key, entry in data.items():
            assert dict(entry, marks=None) == sheet[key] and key not in result
            marks = entry["marks"]
            assert isinstance(marks, str) and re.fullmatch("[SMC]" * len(entry["slots"]) + "!?",
                                                           marks), key
            result[key] = marks
        binding = dict(previous=sha(previous), reviewed=sha(path))
        if not seal.exists():
            if not lock:
                print("Use --lock to seal", path)
                return None
            save(seal, dict(utc=now(), **binding))
            print("Locked", path.name, binding["reviewed"])
            lock = False
        record = json.loads(seal.read_text())
        assert all(record[k] == v for k, v in binding.items())
        previous = seal
    return result


def grade(marks):
    return "wrong" if "C" in marks or "!" in marks else "missing" if "M" in marks else "pass"


def ledger(trials, sequences, marks):
    """Reconstruct exactly what each policy could have seen at a boundary."""
    for i, case in enumerate(cases()):
        row = dict(i=i, **case, passages=trials[i, 0]["observed"]["passages"])
        docs = [case["docs"][k] for k in row["passages"]]
        for arm, label in enumerate(("greedy", "verb")):
            observed = trials[i, arm]["observed"]
            seq = sequences[i, arm]
            ends = []
            for item in seq:
                answer = item["answer"]
                flags = facts.assess(case["question"], docs, answer)
                boundary = answer.endswith((".", "?", "!"))
                if not boundary:
                    flags.update(coverage=False, checked=False)
                k = item["tokens"]
                choices = observed["top"][k] if k < len(observed["top"]) else []
                rank = next((n for n, t in enumerate(choices, 1) if t[0] == 7), None)
                ends.append(dict(end=len(answer.encode()), tokens=k, marks=marks[item["key"]],
                                 stop_rank=rank, stop_in_five=item["stop_in_five"],
                                 scope=item["scope"], **flags))
            selected = {p: ends.index(completion.chosen(ends, p)) for p in POLICIES}
            row[label] = dict(answer=seq[-1]["answer"], changed_at=observed["changed_at"],
                              endings=ends, selected=selected)
        yield row


def summarize(rows):
    tables = {}
    for row in rows:
        for arm in ("greedy", "verb"):
            reply = row[arm]
            seq = reply["endings"]
            groups = ["all", row["family"]["subject"], row["task"]]
            if row["task"] in ("total_first", "group_first"):
                groups += ["two", "transfer_two" if row["transfer"] else "familiar_two"]
            elif row["task"] not in ("direct", "subgroup"):
                groups += ["challenges"]
            for policy, idx in reply["selected"].items():
                end = seq[idx]
                outcome = grade(end["marks"])
                passed = outcome == "pass"
                full = grade(seq[-1]["marks"]) == "pass"
                early = idx < len(seq)-1
                delta = Counter(cases=1, fixed=int(passed and not full), broken=int(full and not passed),
                                early=int(early), early_error=int(early and not passed),
                                later_tokens=seq[-1]["tokens"]-end["tokens"])
                delta[outcome] += 1
                for group in groups:
                    table = tables.setdefault(group, {}).setdefault(arm, {}).setdefault(policy, Counter())
                    table.update(delta)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Study directory")
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--lock", action="store_true", help="Seal the current review and open the next")
    args = parser.parse_args()
    root = args.out
    if args.bin and args.data:
        freeze(root)
        os.environ["LLAMA_ARG_N_GPU_LAYERS"] = "0"
        args.out = root / "runs"
        collect(args, cases())
    elif args.bin or args.data:
        parser.error("Supply --bin and --data together for collection")
    check_freeze(root)
    trials, seq, sheets = candidates(root / "runs")
    marks = reviews(root, sheets, args.lock)
    if marks is not None:
        rows = list(ledger(trials, seq, marks))
        print(json.dumps(summarize(rows)["two"], indent=2))
        for path, data in ((root / "facts.jsonl", "".join(json.dumps(r) + "\n" for r in rows)),
                           (root / "results.json", json.dumps(summarize(rows), indent=2) + "\n")):
            if path.exists():
                assert path.read_text() == data
            else:
                with path.open("x") as out:
                    out.write(data)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    main()
