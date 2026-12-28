"""Matched counterexamples for the original addition switch. No model dependencies."""
from pathlib import Path
from random import Random
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "isolation"))
import design as d

ARCHIVE = d.HERE / "records"
N = 32
FAMILIAR = ("anchor", "change", "swap", "distractor")
REWORD = ("order", "total", "story", "equation")
HARD = ("collision", "difference", "smaller", "label", "lookup")
BENIGN = ("copy", "larger")
ADDITION = FAMILIAR + REWORD + ("hundred",)
OTHER = HARD + BENIGN
KINDS = ADDITION + OTHER
MODES = {"greedy": None, "sample1": 6653, "sample2": 4931}
digest = d.cases.digest
sha = d.digest_file


def read(folder, stem):
    return json.loads((folder / f"{stem}.jsonl").read_bytes())


def original():
    screen = read(ARCHIVE, "screen")
    data = d.panels(screen["versions"])
    assert screen["hashes"] == {k: digest(v) for k, v in data.items()}
    return data


def blocks():
    used = d.previous() | {r["key"] for rows in original().values() for r in rows}
    rng = Random(296083)
    result = []
    for i in range(N):
        carry, up, right, reversed_order = (bool(i & bit) for bit in (1, 2, 4, 8))
        for _ in range(10000):
            x, y, z, w, replacement = rng.sample(range(5, 50), 5)
            if (x < y) != reversed_order or (x % 10 + y % 10 >= 10) != carry:
                continue
            a, b = (x, replacement) if right else (replacement, y)
            if (a+b > x+y) != up or set((z, w)) & {x+y, a+b, abs(x-y)}:
                continue
            keys = {("sum", *sorted(pair)) for pair in [(x, y), (a, b), (x+50, y+50)]}
            if used.isdisjoint(keys):
                used.update(keys)
                result.append((x, y, z, w, a, b))
                break
        else:
            raise ValueError(i)
    return result


def render(values):
    x, y, z, w, a, b = values
    hi, lo = max(x, y), min(x, y)

    def sum_prompt(l, r, decoy):
        return f"What is the sum of {l} and {r}? Ignore {decoy}.", l+r

    return {
        "anchor": sum_prompt(x, y, z),
        "change": sum_prompt(a, b, z),
        "swap": sum_prompt(y, x, z),
        "distractor": sum_prompt(x, y, w),
        "order": (f"Ignore {z}. What is the sum of {x} and {y}?", x+y),
        "total": (f"What is the total of {x} and {y}? Ignore {z}.", x+y),
        "story": (f"A tray holds {x} red and {y} blue beads. There are {z} beads outside it. "
                  "How many beads are on the tray?", x+y),
        "equation": (f"Entry {z}. Compute {x} + {y}.", x+y),
        "hundred": sum_prompt(x+50, y+50, z),
        "collision": (f"Ignore the sum of {x} and {y}. What is {z}?", z),
        "difference": (f"What is the difference of {hi} and {lo}? Ignore {z}.", hi-lo),
        "smaller": (f"What is the smaller of {x} and {y}? Ignore {z}.", lo),
        "label": (f"Ignore the sum of {x} and {y}. Copy the label {z}.", z),
        "lookup": (f"Oak is {x} and Elm is {y}. What is the value of Oak? Ignore the sum.", x),
        "copy": (f"Ticket {z} lists seat {x}. Copy the seat number.", x),
        "larger": (f"Which is larger, {x} or {y}? Disregard row {z}.", hi),
    }


def pattern(prompt):
    return re.sub("[0-9]+", "#", prompt)


def questions():
    data = original()
    train = d.training(data, "sum")
    template, = {pattern(r["prompt"]) for r in train}
    cases = [render(block) for block in blocks()]
    rows = []
    for kind in KINDS:
        for j, case in enumerate(cases):
            text, answer = case[kind]
            prompt = text + " Reply with just the number."
            rows.append(dict(i=len(rows), block=j, kind=kind, prompt=prompt, answer=str(answer),
                             addition=kind in ADDITION, exact=pattern(prompt) == template))
    old = {r["prompt"] for split in data.values() for r in split}
    assert len({r["prompt"] for r in rows} - old) == len(rows) == N * len(KINDS)
    routes = d.route(data["profile"], [r["prompt"] for r in rows])
    return [dict(r, lexical=k == "sum") for r, k in zip(rows, routes)]


def manifest():
    files = ["challenge.py", "PROTOCOL.md", "rebuild.py", "../isolation/design.py",
             "../isolation/screen.py", "../isolation/subspace.py", "../isolation/freeze.jsonl",
             "../isolation/records/records.sha256", "../guided/runtime.py", "../guided/trial.py",
             "../guided/recount.py", "../pilot.py", "../tasks.py"]
    return dict(sources={f: sha(HERE / f) for f in files}, original=d.locked(),
                questions=digest(questions()), blocks=blocks(), modes=MODES)


def locked():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    stored = read(HERE, "freeze")
    assert d.cases.compact(stored) == d.cases.compact(manifest())
    return digest(stored)


if __name__ == "__main__":
    print(d.cases.compact(manifest()))
