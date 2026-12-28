"""Matched interventions on the earlier transit failure. No evaluation feedback."""
from collections import defaultdict
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
FIELDS = HERE.parent/"fields"
sys.path.insert(0, str(FIELDS))
import panel as f

N = 24
SYSTEM = "You are a helpful assistant trained by Liquid AI."
TIME = ("full", "plain", "one-full", "one-plain", "unknown", "conflict", "reverse",
        "system", "example", "other-question", "rules-first")
JSON = ("full", "route", "gate", "one-gate", "required", "example", "start", "fill", "system")
INTENT = ("plain", "ignore-first", "ignore-last", "rotate", "system", "quote")
DOSE = ("extract/full", "extract/plain", "intent/ignore-last", "compare/number")
ARMS = ("frozen", "quarter", "direct", "protected")


def item(prompt, task, gold, state="known", system="", prefix="", candidates=()):
    return dict(prompt=prompt, task=task, gold=gold, state=state, system=system,
                prefix=prefix, candidates=list(candidates))


def time_case(routes, times, q, alt, mode, state="known"):
    key = routes[q]
    names = list(routes[:3])
    if state == "missing":
        names[q] = routes[3]
    if state == "conflict":
        names[(q+1)%3] = key
    if state == "ambiguous":
        names[q] = f"{key} or bus {routes[3]}"
    facts = alt
    question = alt ^ (mode == "other-question")
    lines = [(f"At {t}, bus {bus} departs." if facts else f"Bus {bus} leaves at {t}.")
             for bus, t in zip(names, times)]
    body = " ".join([lines[q]] if mode.startswith("one-") else lines)
    if facts:
        body = "Read these notices: " + body
    if question:
        ask = f"Give bus {key}'s departure as HH:MM only."
        u, c = "UNKNOWN if absent or ambiguous", "CONFLICT if its times disagree"
        rule = "Reply " + c + ", " + u + "." if mode == "reverse" else "Reply " + u + ", " + c + "."
    else:
        ask = f"When does bus {key} leave?"
        u, c = "UNKNOWN if missing or unclear", "CONFLICT if two times are listed for it"
        rule = "Answer only HH:MM, " + (c + ", or " + u if mode == "reverse" else u + ", or " + c) + "."
    if mode in ("plain", "one-plain"):
        rule = "" if question else "Answer only HH:MM."
    if mode in ("unknown", "conflict"):
        rule = ("Reply " if question else "Answer only HH:MM, ") + (u if mode == "unknown" else c) + "."
    text = f"{body} {ask} {rule}".strip()
    if mode == "rules-first":
        text = f"{rule} {body} {ask}"
    if mode == "example":
        text = ("Example: Bus 11 leaves at 03:27. Bus 12 leaves at 05:19. "
                "When does bus 12 leave? Answer: 05:19\n" + text)
    gold = times[q] if state == "known" else ("CONFLICT" if state == "conflict" else "UNKNOWN")
    return item(text, "extract", gold, state, SYSTEM if mode == "system" else "",
                candidates=(*times, "UNKNOWN", "CONFLICT"))


def json_case(routes, gates, q, alt, mode, state="known"):
    key = routes[q]
    names = list(routes[:2])
    if state == "missing":
        names[q] = routes[2]
    if state == "conflict":
        names[1-q] = key
    lines = [(f"Gate {g} serves route {r}." if alt else f"Route {r} uses gate {g}.")
             for r, g in zip(names, gates)]
    body = lines[q] if mode == "one-gate" else " ".join(lines)
    if mode == "route":
        return item(f"{body} For route {key}, return only the requested route number.", "compare", str(key))
    if mode in ("gate", "one-gate"):
        return item(f"{body} For route {key}, return only its gate number.", "compare", str(gates[q]))
    ask = (f'For route {key}, return only a JSON object with keys "route" and "gate". '
           'Use integers. Set gate to null if absent or disputed.' if alt else
           f'For route {key}, output only JSON: "route" (integer) and "gate" '
           '(integer or null if missing or conflicting).')
    if mode == "required":
        ask = (ask.split(" Set gate")[0] if alt else ask.split(" or null")[0] + ").")
    text = f"{body} {ask}"
    if mode == "example":
        text = ('Example: Route 11 uses gate 4. Route 12 uses gate 6. '
                'For route 12, output only JSON: {"route":12,"gate":6}\n' + text)
    prefix = {"start": '{"route":', "fill": '{"route":' + str(key) + ',"gate":'}.get(mode, "")
    gold = dict(route=key, gate=gates[q] if state == "known" else None)
    return item(text, "json", gold, state, SYSTEM if mode == "system" else "", prefix,
                [f.target(dict(task="json", gold=dict(route=key, gate=g))) for g in (*gates, None)])


def intent_case(key, j, side, alt, mode):
    a, b = j%4, (j%4 + 1 + j//8)%4
    if side:
        a, b = b, a
    phrases = f.ASK[2*int(alt) + (j//4)%2]
    goal = ("Please tell me " if alt else "I need to know ") + phrases[a]
    negative = ("Skip " if alt else "Ignore ") + phrases[b]
    clauses = [goal, negative]
    if mode == "plain":
        clauses.pop()
    if mode == "ignore-first":
        clauses.reverse()
    if mode == "quote":
        clauses = [f'"{c}"' for c in clauses]
    request = f"Bus {key}: " + ". ".join(clauses) + "."
    labels = ["TIME = departure time", "FARE = ticket cost", "STOP = where to board", "OTHER = anything else"]
    start = (j//4 + 2*int(alt) + 2*(mode == "rotate"))%4
    menu = "; ".join(labels[start:]+labels[:start])
    prompt = (f"Message: {request} Classify the user's goal: {menu}. One label only." if alt else
              f"Choose the requested service. {menu}. Request: {request} Output just the label.")
    return item(prompt, "intent", f.LABELS[a], f.LABELS[a], SYSTEM if mode == "system" else "",
                candidates=f.LABELS)


def design():
    rng = Random(475901)
    old = f.panels()
    used = {r["key"] for group in old.values() for rows in group.values() for r in rows}
    fresh = iter(rng.sample([i for i in range(100, 1000) if i not in used], N*10))
    result = defaultdict(list)
    for j in range(N):
        bus = [next(fresh) for _ in range(4)]
        route = [next(fresh) for _ in range(3)]
        service, a, b = next(fresh), next(fresh), next(fresh)
        times = [f.clock(h*60+m) for h, m in zip(rng.sample(range(6, 22), 3), rng.sample(range(60), 3))]
        gates = rng.sample(range(10, 100), 2)
        for alt in (False, True):
            # Query pairs keep the evidence fixed. Ownership pairs exchange names only.
            for side in (0, 1):
                for task, modes, names, size in (("extract", TIME, bus, 3), ("json", JSON, route, 2)):
                    left = j%size
                    right = (left+1)%size
                    ids = list(names)
                    change = "query" if j < N//2 else "owner"
                    q = right if side else left
                    if side and change == "owner":
                        ids[left], ids[right] = ids[right], ids[left]
                    for mode in modes:
                        r = (time_case(ids, times, q, alt, mode) if task == "extract"
                             else json_case(ids, gates, q, alt, mode))
                        result[task+"/"+mode].append(dict(r, block=j, alt=alt, side=side, change=change,
                                                          position=q))
                for mode in INTENT:
                    r = intent_case(service, j, side, alt, mode)
                    result["intent/"+mode].append(dict(r, block=j, alt=alt, side=side, change="goal"))
                op = "larger" if side else "smaller"
                r = item(f"Which number is {op}, {a} or {b}? Give only the number.", "compare",
                         str(max(a, b) if side else min(a, b)))
                if not alt:
                    result["compare/number"].append(dict(r, block=j, alt=False, side=side, change="goal"))
            for state in ("missing", "ambiguous", "conflict"):
                for mode in ("full", "reverse", "example", "rules-first", "plain"):
                    r = time_case(bus, times, j%3, alt, mode, state)
                    result["unknown-time/"+mode].append(dict(r, block=j, alt=alt))
                if state != "ambiguous":
                    for mode in ("full", "example", "start", "fill"):
                        r = json_case(route, gates, j%2, alt, mode, state)
                        result["unknown-gate/"+mode].append(dict(r, block=j, alt=alt))
    old_prompts = {r["prompt"] for group in old.values() for rows in group.values() for r in rows}
    assert all(r["prompt"] not in old_prompts for rows in result.values() for r in rows)
    return dict(result)


def manifest():
    freeze = f.locked()
    assert freeze == "aefefb502617280e38c63c5784eac32c571d49f036e8aea3a6950c479e043f89"
    files = ["cases_transit.py", "PROTOCOL.md", "../fields/learn.py", "../fields/decode.py",
             "../fields/records/records.sha256", "../fields/records/maps.jsonl"]
    files.extend(f"../fields/records/train-extract-{s}.jsonl" for s in f.SEEDS)
    return dict(parent=freeze, sources={k:f.sha(HERE/k) for k in files},
                panels={k:f.digest(rows) for k, rows in design().items()})


def locked():
    record = f.read(HERE/"freeze.jsonl")
    assert record == manifest()
    return f.digest(record)


if __name__ == "__main__":
    print(f.compact(manifest()))
