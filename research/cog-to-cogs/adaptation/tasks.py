"""Generate the paired pilot, seal all four splits and grade complete drafts.

No model dependencies. Only train and dev are used by the pilot runner.
"""
from hashlib import sha256
import json
from pathlib import Path
import random
import re


HERE = Path(__file__).resolve().parent
SPLITS = {"train": (71203, 18), "dev": (18191, 12),
          "in_domain": (92399, 12), "out_of_domain": (36787, 12)}
INSTRUCTION = "Reply with just the number."
EOS = 7


def digest(data):
    return sha256(data).hexdigest()


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def example(split, family, reverse, fields):
    """Return prompt, numeric answer, and a template-independent problem key."""
    a, b, c, d = fields
    if family == "balance":
        if split == "train":
            text = (f"A bin holds {a} bolts. I put in {b} bolts and take out {c} bolts. "
                    f"A second bin holds {d} bolts. How many bolts are in the first bin now?")
        elif split == "dev":
            text = (f"The blue shelf has {d} books. The red shelf has {a} books. "
                    f"On the red shelf, {c} books are removed, then {b} books are added. "
                    "How many books are now on the red shelf?")
        else:
            text = (f"At dawn the west pond has {a} ducks and the east pond has {d}. "
                    f"During the day {b} ducks land on the west pond and {c} fly away from it. "
                    "At dusk how many ducks are on the west pond?")
        answer = a + b - c
        key = (family, *sorted((a, b)), c)
    elif family == "update":
        x, y = {"train": ("P", "Q"), "dev": ("West", "East"),
                "in_domain": ("Lime", "Plum")}[split]
        one, two = ((y, d), (x, c)) if reverse else ((x, c), (y, d))
        if split == "train":
            text = (f"Start: {x}={a}, {y}={b}. Set {one[0]} to {one[1]}. "
                    f"Set {two[0]} to {two[1]}. What is the final value of {x}?")
        elif split == "dev":
            text = (f"Original room assignments: {x} {a}, {y} {b}. "
                    f"Correction: {one[0]} moves to room {one[1]}; {two[0]} moves to room {two[1]}. "
                    f"What is the current room number for {x}?")
        else:
            text = (f"Old ticket numbers: {y} {b} and {x} {a}. "
                    f"Replacement tickets: {one[1]} for {one[0]}, {two[1]} for {two[0]}. "
                    f"Which ticket number should {x} use now?")
        answer = c
        key = (family, a, c)
    elif family == "schedule":
        text = (f"Trains {a} and {b} depart at 09:{c:02} and 09:{d:02} respectively. "
                "Which train number departs first?")
        answer = a if c < d else b
        key = (family, *sorted(((a, c), (b, d))))
    elif family == "lookup":
        text = (f"Routes {a} and {b} lead to depots North and South, respectively. "
                f"North serves gate {c}; South serves gate {d}. "
                f"Which gate number does route {b if reverse else a} reach?")
        answer = d if reverse else c
        key = (family, b if reverse else a, answer)
    else:
        raise ValueError(family)
    return f"{text} {INSTRUCTION}", answer, key


def generate(split):
    seed, pairs = SPLITS[split]
    rng = random.Random(seed)
    families = ("schedule", "lookup") if split == "out_of_domain" else ("balance", "update")
    rows, used = [], set()
    for family in families:
        for i in range(pairs):
            # Per family, two thirds require a changed answer. Balance the
            # order of updates within the changed and unchanged groups.
            change, reverse = i % 3 != 2, i % 2 == 1
            while True:
                a, b, c, d, e = rng.sample(range(2, 30), 5)
                if family == "balance" and a <= c:
                    continue
                if family == "schedule" and ((c < d) != (e < d)) != change:
                    continue
                index = {"balance": 1 if change else 3, "update": 2 if change else 3,
                         "schedule": 2, "lookup": 3 if reverse == change else 2}[family]
                first = [a, b, c, d]
                second = first.copy()
                second[index] = e
                pair = [example(split, family, reverse, f) for f in (first, second)]
                # A second split can never receive the same arithmetic
                # problem just by swapping addends or changing a distractor.
                keys = {key for _, _, key in pair}
                if split != "out_of_domain" and any(
                        int(digest(encoded(key)), 16) % 3 != list(SPLITS).index(split) for key in keys):
                    continue
                if not used.intersection(keys):
                    break
            assert (pair[0][1] != pair[1][1]) == change
            for (text, answer, key), fields in zip(pair, (first, second)):
                used.add(key)
                rows.append(dict(i=len(rows), family=family, change=change, reverse=reverse,
                                 fields=fields, prompt=text, answer=str(answer), key=key))
    return rows


def grade(text, ended):
    """Only a complete decimal integer can earn reward; no substring credit."""
    if not ended:
        return "limit"
    if not re.fullmatch(r"0|[1-9][0-9]*", text.strip()):
        return "invalid"
    return "integer"


def score(row, text, ended):
    result = grade(text, ended)
    if result != "integer":
        return result
    return "correct" if text.strip() == row["answer"] else "wrong"


def repeated(ids):
    """At least three consecutive copies of a one-, two- or three-token span."""
    return any(ids[j:j + 3 * width] == ids[j:j + width] * 3
               for width in (1, 2, 3) for j in range(len(ids) - 3 * width + 1))


def manifest():
    result = {"generator_sha256": digest(Path(__file__).read_bytes()), "splits": {}}
    seen, prompts = set(), set()
    for name, (seed, count) in SPLITS.items():
        rows = generate(name)
        keys = {row["key"] for row in rows}
        texts = {row["prompt"] for row in rows}
        assert len(rows) == len(texts) == count * 4
        assert not seen.intersection(keys), name
        assert not prompts.intersection(texts), name
        seen.update(keys)
        prompts.update(texts)
        result["splits"][name] = dict(seed=seed, pairs=len(rows) // 2, sha256=digest(encoded(rows)))
    return result


def load(split):
    if split not in ("train", "dev"):
        raise ValueError("Reserved partitions are sealed for later work")
    lock = json.loads((HERE / "task_manifest.json").read_text())
    assert lock["generator_sha256"] == digest(Path(__file__).read_bytes())
    rows = generate(split)
    assert digest(encoded(rows)) == lock["splits"][split]["sha256"]
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    print(json.dumps(manifest(), sort_keys=True, indent=2))
