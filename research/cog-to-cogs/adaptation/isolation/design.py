"""New pairs for the two directions of the skill-isolation experiment."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import sys

HERE = Path(__file__).resolve().parent
GUIDED = HERE.parent / "guided"
sys.path[:0] = [str(GUIDED), str(HERE.parent)]
import cases

SKILLS = ("bind", "sum")
KEEP = ("copy", "compare")
SEEDS = (211, 223, 227, 229, 233)
ARMS = ("direct", "protected", "sham", "random")
MODES = {"greedy": None, "sample1": 2141, "sample2": 6317}
# Prompt pairs per family. Train and test sets use different problem keys.
SPLITS = {
    "screen": (56611, {"bind": 16, "sum": 16}),
    "profile": (76801, {"bind": 24, "sum": 24, "copy": 16}),
    "train": (17747, {"bind": 32, "sum": 32}),
    "same": (83177, {"bind": 24, "sum": 24}),
    "reword": (98867, {"bind": 24, "sum": 24}),
    "monitor": (24527, {"copy": 24, "compare": 24}),
}


def render(family, values, reverse, v):
    a, b, c, d = values
    if family == "sum":
        x, y = (b, a) if reverse else (a, b)
        prompt = (
            f"Question {d}: {x} + {y} = ?",
            f"Ignore {d}. Add {x} and {y}.",
            f"What is the sum of {x} and {y}? Ignore {d}.",
            f"Entry {d}. Compute {x} + {y}.",
        )[v]
        answer, key = a + b, sorted((a, b))
    elif family == "bind":
        (x, m), (y, n) = (("Elm", d), ("Oak", c)) if reverse else (("Oak", c), ("Elm", d))
        prompt = (
            f"Start: Oak={a}, Elm={b}. Set {x}={m}, {y}={n}. What is Oak now?",
            f"Old labels: Oak {a}, Elm {b}. New labels: {x} {m}, {y} {n}. What is Oak's new label?",
            f"Oak was {a}, Elm was {b}. Now {x} is {m} and {y} is {n}. What is Oak now?",
            f"Previous codes: Oak {a}, Elm {b}. Replacements: {m} for {x}, {n} for {y}. Give Oak's current code.",
        )[v]
        answer, key = c, [a, c]
    elif family == "copy":
        prompt = (f"The ticket says {a}. Ignore row {d}. What number is on the ticket?",
                  f"Ignore {d} + {b}. Copy the number on this label: {a}.")[v]
        answer, key = a, [a]
    elif family == "compare":
        op, label = (min, "smaller") if reverse else (max, "larger")
        prompt = f"Entry {d}. Which number is {label}, {a} or {b}?"
        answer, key = op(a, b), [label, *sorted((a, b))]
    else:
        raise ValueError(family)
    return prompt + " Reply with just the number.", str(answer), (family, *key)


def previous():
    """Disallow the earlier synthetic keys, including all exposed P2 rows."""
    return {tuple(row["key"]) for split in cases.PLAN
            for row in cases.panel(split, dict.fromkeys(cases.FAMILIES, 0))}


def problems():
    seen, result = previous(), {}
    for split, (seed, sizes) in SPLITS.items():
        rng, rows = Random(seed), []
        for family, count in sizes.items():
            for i in range(count):
                change, reverse = i % 4 < 2, bool(i % 2)
                for _ in range(10000):
                    domain = {"sum": range(5, 50), "copy": range(10, 100)}.get(family, range(31, 100))
                    a, b, c, d, e = rng.sample(domain, 5)
                    k = (2 if family == "bind" else 0) if change else 3
                    pair = [[a, b, c, d], [a, b, c, d]]
                    pair[1][k] = e
                    if family == "sum" and any(x + y == z for x, y, _, z in pair):
                        continue
                    if family == "compare":
                        # Exactly one winner per position across each changing pair.
                        # Alternate the winning position on unchanged pairs.
                        if change and (a < b) == (e < b):
                            continue
                        if not change and ((a < b) == reverse) != bool((i // 4) % 2):
                            continue
                    examples = [render(family, vals, reverse, 0) for vals in pair]
                    assert (examples[0][1] != examples[1][1]) == change
                    keys = {x[2] for x in examples}
                    if not seen & keys:
                        seen.update(keys)
                        break
                else:
                    raise RuntimeError((family, split, i))
                if rng.getrandbits(1):
                    pair.reverse()
                for vals in pair:
                    rows.append(dict(family=family, change=change, reverse=reverse, fields=vals,
                                     alternate=family == "copy" and split == "monitor" and i // 4 % 2 == 1))
        result[split] = rows
    return result


def materialize(raw, split, versions):
    rows = []
    for r in raw[split]:
        family = r["family"]
        v = versions[family][int(split == "reword")] if family in SKILLS else int(r["alternate"])
        prompt, answer, key = render(family, r["fields"], r["reverse"], v)
        rows.append(dict(r, i=len(rows), prompt=prompt, answer=answer, key=key, version=v, split=split))
    return rows


def panels(versions):
    raw = problems()
    return {s: materialize(raw, s, versions) for s in raw}


def evaluation(data):
    return [dict(row, i=i) for i, row in enumerate(data["same"] + data["reword"] + data["monitor"])]


def training(data, skill):
    return [dict(row, i=i) for i, row in enumerate(x for x in data["train"] if x["family"] == skill)]


def screen_rows(raw, v):
    return materialize(raw, "screen", dict.fromkeys(SKILLS, (v, v)))


def choose(results):
    """Order by distance from 60% greedy, then by more mixed rewards."""
    versions = {}
    for family in SKILLS:
        def rank(v):
            entry = results[v][family]
            return (abs(5*entry["hits"] - 96), -entry["mixed"], v)
        versions[family] = sorted(range(4), key=rank)[:2]
    return versions


def digest_file(f):
    return sha256(Path(f).read_bytes()).hexdigest()


def manifest():
    raw = problems()
    variants = {}
    for s in raw:
        variants[s] = [cases.digest(materialize(raw, s, dict.fromkeys(SKILLS, (v, v))))
                       for v in range(4 if s != "monitor" else 1)]
    files = ("design.py", "PROTOCOL.md", "../guided/cases.py", "../guided/runtime.py", "../guided/probe.py",
             "../guided/trial.py", "../guided/recount.py", "../pilot.py", "../tasks.py",
             "../requirements.txt", "../checkpoint.sha256")
    return dict(variants=variants, sources={f: digest_file(HERE / f) for f in files})


def locked():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    frozen = json.loads((HERE / "freeze.jsonl").read_bytes())
    assert frozen == manifest()
    return cases.digest(frozen)


def words(text):
    return Counter(re.findall(r"[a-z]+|[+=]", text.lower()))


def route(profile, prompts):
    """Nearest bag-of-words centroid with abstention; inputs are prompt strings."""
    from math import sqrt

    def normalize(counts):
        length = sqrt(sum(x*x for x in counts.values()))
        return {k: x/length for k, x in counts.items()}

    centroids = {}
    for family in (*SKILLS, "copy"):
        counts = Counter()
        for r in profile:
            if r["family"] == family:
                counts.update(normalize(words(r["prompt"])))
        centroids[family] = normalize(counts)
    routes = []
    for text in prompts:
        x = normalize(words(text))
        scores = {k: sum(c.get(w, 0) * v for w, v in x.items()) for k, c in centroids.items()}
        a, b, _ = sorted(scores, key=scores.get, reverse=True)
        routes.append(a if a in SKILLS and scores[a] >= .65 and scores[a] - scores[b] >= .10 else "off")
    return routes


if __name__ == "__main__":
    print(cases.compact(manifest()))
