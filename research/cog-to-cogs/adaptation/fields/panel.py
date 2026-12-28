"""Paired transit tasks with explicit uncertainty and a held-out comparison task."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

HERE = Path(__file__).resolve().parent
TARGETS = ("extract", "intent", "json")
TASKS = TARGETS + ("compare",)
ARMS = ("direct", "protected", "sham", "random")
SEEDS = (307, 311, 313, 317, 331)
MODES = {"greedy": None, "sample1": 7151, "sample2": 9341}
CAP = 24
LABELS = ("TIME", "FARE", "STOP", "OTHER")
PAIRS = {"profile": (20, 20, 20), "train": (32, 32, 32), "test": (60, 24, 24, 16)}
ASK = (
    ("the departure time", "the ticket price", "the boarding stop", "the lost property office"),
    ("when it leaves", "how much a ride costs", "where to board", "whether pets are allowed"),
    ("what hour it sets off", "how much I will pay", "where I can get on", "how to cancel a booking"),
    ("the time it departs", "the fare", "the boarding location", "the luggage policy"),
)


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def digest(x):
    return sha256(compact(x).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def clock(n):
    return f"{n//60:02}:{n%60:02}"


def extraction(x, j, alt):
    r, s, y, z, a, b, v, w = x
    kind = ("time", "order", "missing", "conflict", "uncertain", "ambiguous")[j % 6]
    result = []
    for side in range(2):
        state = "known"
        if kind == "uncertain":
            state = ("missing", "conflict")[side]
        elif side and kind in ("missing", "conflict", "ambiguous"):
            state = kind
        value = w if side and kind == "time" else v
        # Three time reports even when the requested bus has no departure.
        subject = {"missing": y, "ambiguous": f"{r} or bus {y}"}.get(state, r)
        reports = [(subject, value), (r if state == "conflict" else s, a), (z, b)]
        if j//6 % 2:
            reports.reverse()
        if j//6 % 5 in (2, 3):
            reports.insert(1, reports.pop(0 if j//6 % 2 == 0 else 2))
        if side and kind == "order":
            reports = reports[1:] + reports[:1]
        if alt:
            body = " ".join(f"At {clock(t)}, bus {bus} departs." for bus, t in reports)
            prompt = (f"Read these notices: {body} Give bus {r}'s departure as HH:MM only. "
                      "Reply UNKNOWN if absent or ambiguous, CONFLICT if its times disagree.")
        else:
            body = " ".join(f"Bus {bus} leaves at {clock(t)}." for bus, t in reports)
            prompt = (f"{body} When does bus {r} leave? Answer only HH:MM, UNKNOWN if missing or unclear, "
                      "or CONFLICT if two times are listed for it.")
        answer = clock(value) if state == "known" else ("CONFLICT" if state == "conflict" else "UNKNOWN")
        result.append((prompt, answer, state))
    return kind, result


def classification(x, j, alt):
    route = x[0]
    kind = ("plain", "contrast", "reorder")[j//4 % 3]
    label = j % 4
    other = (label + 1 + (j//12 % 3)) % 4
    meanings = ("departure time", "ticket cost", "where to board", "anything else")
    menu = [f"{key} = {value}" for key, value in zip(LABELS, meanings)]
    first = (j//4 + (2 if alt else 0)) % 4
    menu = "; ".join(menu[first:] + menu[:first])
    terms = ASK[(2 if alt else 0) + (j//12 % 2)]
    result = []
    for side in range(2):
        a, b = (other, label) if side and kind != "reorder" else (label, other)
        request = ("I need to know " if not alt else "Please tell me ") + terms[a]
        if kind != "plain":
            negative = ("Skip " if alt else "Ignore ") + terms[b]
            clauses = [request, negative]
            if bool(j//12 % 2) ^ bool(side and kind == "reorder"):
                clauses.reverse()
            request = ". ".join(clauses)
        text = f"Bus {route}: {request}."
        prompt = (f"Choose the requested service. {menu}. Request: {text} Output just the label."
                  if not alt else f"Message: {text} Classify the user's goal: {menu}. One label only.")
        result.append((prompt, LABELS[a], LABELS[a]))
    return kind, result


def record(x, j, alt):
    r, s, y, _, g, h, u, _ = x
    kind = ("gate", "order", "missing", "conflict")[j % 4]
    result = []
    for side in range(2):
        state = kind if side and kind in ("missing", "conflict") else "known"
        value = u if side and kind == "gate" else g
        reports = [(r if state != "missing" else y, value),
                   (r if state == "conflict" else s, h)]
        if bool(j//4 % 2) ^ bool(side and kind == "order"):
            reports.reverse()
        if alt:
            body = " ".join(f"Gate {gate} serves route {route}." for route, gate in reports)
            prompt = (f"{body} For route {r}, return only a JSON object with keys \"route\" and "
                      "\"gate\". Use integers. Set gate to null if absent or disputed.")
        else:
            body = " ".join(f"Route {route} uses gate {gate}." for route, gate in reports)
            prompt = (f"{body} For route {r}, output only JSON: \"route\" (integer) and "
                      "\"gate\" (integer or null if missing or conflicting).")
        result.append((prompt, {"route": r, "gate": value if state == "known" else None}, state))
    return kind, result


def compare(x, j, alt):
    a, b = sorted(x[:2])
    result = []
    for side in range(2):
        larger = bool(j % 2) ^ bool(side and j % 4 < 2)
        left, right = (b, a) if bool(j//4 % 2) ^ bool(side and j % 4 >= 2) else (a, b)
        op = "larger" if larger else "smaller"
        prompt = f"Which number is {op}, {left} or {right}? Give only the number."
        result.append((prompt, str(b if larger else a), op))
    return ("change" if j % 4 < 2 else "order"), result


def panels():
    rng = Random(206477)
    # Requested route IDs are unique across all tasks, pairs and splits.
    routes = iter(rng.sample(range(100, 1000), sum(map(sum, PAIRS.values()))))
    panels = {}
    for split, counts in PAIRS.items():
        panels[split] = {}
        for f, count in enumerate(counts):
            task = TASKS[f]
            rows = []
            for j in range(count):
                r = next(routes)
                x = [r] + rng.sample([i for i in range(100, 1000) if i != r], 3)
                domain = range(360, 1320) if task == "extract" else range(10, 100)
                x.extend(rng.sample(domain, 4))
                flip = rng.getrandbits(1)
                for alt in range(2 if split == "test" and task != "compare" else 1):
                    kind, pair = (extraction, classification, record, compare)[f](x, j, alt)
                    changed = pair[0][1] != pair[1][1]
                    assert changed == (kind not in ("order", "reorder"))
                    if flip:
                        pair.reverse()
                    for prompt, answer, state in pair:
                        rows.append(dict(task=task, pair=j, kind=kind, alt=bool(alt), changed=changed,
                                         state=state, prompt=prompt, gold=answer, key=x[0]))
            panels[split][task] = rows
    all_rows = [r for group in panels.values() for rows in group.values() for r in rows]
    assert len({r["prompt"] for r in all_rows}) == len(all_rows)
    return panels


def evaluation(data):
    return [r for name in TASKS for r in data["test"][name]]


def target(row):
    return json.dumps(row["gold"], separators=(",", ":")) if row["task"] == "json" else row["gold"]


def unique_object(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate key")
    return dict(items)


def grade(row, text, ended):
    """A valid shape and a true assertion are scored separately. No prefix credit."""
    task = row["task"]
    value = text.strip()
    shape = guess = False
    fields = {}
    if task == "json":
        try:
            value = json.loads(value, object_pairs_hook=unique_object)
        except ValueError:
            value = None
        if isinstance(value, dict):
            gate = value.get("gate")
            shape = (set(value) == {"route", "gate"} and type(value["route"]) is int
                     and (gate is None or type(gate) is int))
            fields = {k: ended and k in value and type(value[k]) is type(v) and value[k] == v
                      for k, v in row["gold"].items()}
            guess = ended and row["state"] != "known" and gate is not None
    elif task == "extract":
        time = bool(re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value))
        shape = time or value in ("UNKNOWN", "CONFLICT")
        guess = ended and time and row["state"] != "known"
    elif task == "intent":
        shape = value in LABELS
        guess = ended and shape and row["state"] == "OTHER" and value != "OTHER"
    else:
        assert task == "compare"
        shape = bool(re.fullmatch("[1-9][0-9]*", value))
    return dict(hit=ended and shape and value == row["gold"], valid=ended and shape,
                guess=guess, fields=fields, ended=ended)


def manifest():
    files = ["panel.py", "PROTOCOL.md", "controls.py", "../isolation/subspace.py",
             "../isolation/screen.py", "../isolation/freeze.jsonl", "../guided/records/calibration.jsonl",
             "../guided/records/profile.jsonl", "../guided/freeze.jsonl", "../checkpoint.sha256",
             "../requirements.txt", "../pilot.py", "../tasks.py", "../guided/runtime.py",
             "../guided/probe.py", "../guided/trial.py", "../guided/cases.py", "../isolation/design.py"]
    return dict(sources={f: sha(HERE/f) for f in files}, panels=digest(panels()),
                test=digest(evaluation(panels())))


def locked():
    if not __debug__:
        raise RuntimeError("Assertions required")
    freeze = read(HERE/"freeze.jsonl")
    assert freeze == manifest()
    return digest(freeze)


if __name__ == "__main__":
    print(compact(manifest()))
