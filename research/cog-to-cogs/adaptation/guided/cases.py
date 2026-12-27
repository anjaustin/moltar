"""New P2 examples. Only calibration uses multiple variants of a prompt."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
FAMILIES = ("sum", "bind")
SEEDS = (101, 103, 107, 109, 113)
ARMS = ("A3", "A4", "A5-high", "A5-low", "A5-mix", "A6", "A7-random", "A7-guided")
MODES = {"greedy": None, "sample1": 1729, "sample2": 3733}
# Pairs per family. Each pair changes exactly one number.
PLAN = {
    "calibration": (9159, 8, FAMILIES),
    "profile": (14123, 24, FAMILIES),
    "train": (31891, 16, FAMILIES),
    "dev": (60299, 12, FAMILIES),
    "transfer": (13831, 16, ("extreme", "rule")),
    "retention": (82349, 8, ("copy", "prior")),
}


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)


def digest(obj):
    return sha256(compact(obj).encode()).hexdigest()


def question(family, fields, reverse, variant):
    a, b, c, d = fields
    if family == "sum":
        x, y = (b, a) if reverse else (a, b)
        text = [
            f"Ignore {d}. What is {x} + {y}?",
            f"I have {x} pears. You give me {y} more. You keep {d}. How many pears do I have now?",
            f"A box has {d} pens. A bag holds {x} coins. I add {y} coins to the bag. How many coins are in the bag?",
            f"Kim packed {x} cards and then another {y} cards. Pat packed {d}. How many did Kim pack in all?",
        ][variant]
        answer, key = a + b, sorted((a, b))
    elif family == "bind":
        left, right = (("Cedar", c), ("Birch", d))
        if reverse:
            left, right = right, left
        (x, m), (y, n) = left, right
        text = [
            f"Initially Cedar={a}, Birch={b}. Set {x}={m}, {y}={n}. What is Cedar now?",
            f"At first Cedar had locker {a} and Birch had {b}. Now {x} has locker {m} and {y} has {n}. Which locker is Cedar's now?",
            f"Old tags: Cedar {a}, Birch {b}. Replacements: {m} for {x} and {n} for {y}. What is Cedar's new tag?",
            f"Former tables: Birch {b} and Cedar {a}. New seating: {x} takes table {m}; {y} takes table {n}. Where does Cedar sit now?",
        ][variant]
        answer, key = c, [a, c]
    elif family == "extreme":
        op, label = (min, "smallest") if reverse else (max, "largest")
        text = f"Of {a}, {b} and {c}, which number is the {label}? Ignore the page number {d}."
        answer, key = op(a, b, c), [label, *sorted((a, b, c))]
    elif family == "rule":
        cond = "less" if reverse else "greater"
        text = f"If {a} is {cond} than {b}, output {c}. Otherwise output {d}. Which number should you output?"
        answer = c if (a < b if reverse else a > b) else d
        key = [cond, a, b, c, d]
    elif family == "copy":
        text = f"The label reads {a}. What number is on the label? Ignore row {d}."
        answer, key = a, [a]
    elif family == "prior":
        text = f"Exercise {d}: What integer comes immediately before {a}?"
        answer, key = a - 1, [a]
    else:
        raise ValueError(family)
    return text + " Reply with just the number.", str(answer), [family, *key]


def generate():
    """Keep mathematical keys disjoint across splits and between different pairs."""
    panels, seen = {}, set()
    for split, (seed, count, families) in PLAN.items():
        rng = Random(seed)
        rows = []
        for family in families:
            for j in range(count):
                change, reverse = j % 4 < 2, bool(j % 2)
                for _ in range(10000):
                    domain = range(2, 50) if family == "sum" else range(31, 99)
                    a, b, c, d, e = rng.sample(domain, 5)
                    # Vary the position of the winning value, independently of the label.
                    if family == "extreme" and change:
                        k = (j // 4 + j % 2) % 3
                    elif family == "rule":
                        k = 0 if change else 1
                    else:
                        k = (2 if family == "bind" else 0) if change else 3
                    fields = [[a, b, c, d], [a, b, c, d]]
                    fields[1][k] = e
                    pair = [question(family, f, reverse, 0) for f in fields]
                    if (pair[0][1] != pair[1][1]) != change:
                        continue
                    keys = {compact(q[2]) for q in pair}
                    if not seen & keys:
                        seen.update(keys)
                        break
                else:
                    raise RuntimeError("Cannot construct disjoint tasks")
                if rng.getrandbits(1):
                    fields.reverse()
                for f in fields:
                    rows.append(dict(i=len(rows), family=family, change=change, reverse=reverse, fields=f))
        panels[split] = rows
    return panels


def panel(split, variants=None):
    if variants is None:
        variants = {}
    rows = []
    for r in generate()[split]:
        v = variants[r["family"]] if split in ("calibration", "profile", "train") else 3
        assert v == 3 or v in range(3)
        prompt, answer, key = question(r["family"], r["fields"], r["reverse"], v)
        rows.append(dict(r, prompt=prompt, answer=answer, key=key))
    return rows


def manifest():
    files = ["cases.py", "PROTOCOL.md", "../pilot.py", "../tasks.py",
             "../checkpoint.sha256", "../requirements.txt"]
    sources = {f: sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    splits = {}
    for name in PLAN:
        variants = range(3) if name in ("calibration", "profile", "train") else [3]
        splits[name] = [digest(panel(name, dict.fromkeys(FAMILIES, v))) for v in variants]
    return dict(sources=sources, panels=splits)


def locked():
    assert manifest() == json.loads((HERE / "freeze.jsonl").read_text())
    return digest(manifest())


def choose(screen):
    """Maximize mixed four-draw rewards per family, breaking ties by template ID."""
    chosen = {}
    for fam in FAMILIES:
        scores = [sum(0 < sum(x["grade"] == "correct" for x in group) < 4
                      for group, r in zip(block, panel("calibration", dict.fromkeys(FAMILIES, v)))
                      if r["family"] == fam) for v, block in enumerate(screen)]
        chosen[fam] = scores.index(max(scores))
    return chosen


if __name__ == "__main__":
    print(compact(manifest()))
