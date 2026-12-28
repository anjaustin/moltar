"""New complete timetables, paired changes of ownership and unedited controls."""
from itertools import permutations
from pathlib import Path
from random import Random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"diagnosis"))
import cases_transit as c
from cases_transit import f

SEEDS = (307, 311, 313, 317, 331)
ARMS = ("reference", "select", "shuffled", "protected")
POLICIES = ("frozen", *ARMS)
CORE = ("familiar", "rewrite", "reorder")
MONITORS = ("full", "missing", "conflict", "intent", "gate", "compare")
PERMS = tuple(permutations(range(3)))
MAPS = c.FIELDS/"records"


def rotate(items, step):
    return items[step:] + items[:step]


def prompt(ids, times, query, alt):
    if alt:
        body = "\n".join(f"{clock} | Route {bus}" for bus,clock in zip(ids,times))
        text = (f"Departure board:\n{body}\nAt what time does route {query} depart? "
                "Respond with the time alone in HH:MM format.")
    else:
        body = " ".join(f"Bus {bus} leaves at {clock}." for bus,clock in zip(ids,times))
        text = f"{body} When does bus {query} leave? Answer only HH:MM."
    answers = re.findall(r"\b\d\d:\d\d\b", text)
    assert answers == times
    return c.item(text, "extract", times[ids.index(query)], candidates=answers)


def keys(rng):
    previous = {r["key"] for split in f.panels().values() for rows in split.values() for r in rows}
    previous.update(int(x) for rows in c.design().values() for r in rows
                    for x in re.findall(r"\b\d{3}\b", r["prompt"]))
    pool = [i for i in range(100, 1000) if i not in previous]
    assert len(pool) == 380
    rng.shuffle(pool)
    return pool


def clocks(rng, seen, defaults, same, include):
    """Use disjoint HH:MM values. Half of each stratum has one :00 or :30."""
    if include:
        h, m = defaults.pop()
    else:
        h, m = rng.randrange(24), None
    hours = [h]*3 if same else [h] + rng.sample([n for n in range(24) if n != h], 2)
    minutes = []
    for hour in hours:
        choices = [n for n in range(60) if n not in (0, 30) and n not in minutes
                   and (hour, n) not in seen]
        minute = m if not minutes and include else rng.choice(choices)
        assert (hour, minute) not in seen
        seen.add((hour, minute))
        minutes.append(minute)
    result = [f.clock(60*a+b) for a,b in zip(hours, minutes)]
    rng.shuffle(result)
    return result


def panels():
    rng = Random(631749)
    pool = keys(rng)
    data = {k: [] for k in ("train", *CORE, *MONITORS)}
    seen = set()
    defaults = [(hour, m) for hour in range(24) for m in (0, 30)]
    rng.shuffle(defaults)
    for train, count in ((True, 32), (False, 48)):
        for block in range(count):
            same, include = bool(block % 2), bool((block//2) % 2)
            times = clocks(rng, seen, defaults, same, include)
            ids = [pool.pop() for _ in range(3)]
            queries = rng.sample(ids, 3)
            other = rotate(ids, 1 + block//4 % 2)
            shift = 1 + block//8 % 2
            for name in ("train",) if train else CORE:
                versions = ([(rotate(ids, shift), rotate(times, shift))] if name == "reorder"
                            else [(ids, times), (other, times)])
                for version, (names, values) in enumerate(versions):
                    for query in queries:
                        row = prompt(names, values, query, name in ("rewrite", "reorder"))
                        data[name].append(dict(row, block=block, same=same, rounded=include,
                                               version=version, query=query))
            if not train:
                for k, state in (("full", "known"), ("missing", "missing"), ("conflict", "conflict")):
                    row = c.time_case(ids + [pool[block%20]], times, block%3, False, "full", state)
                    data[k].append(dict(row, block=block))
    assert len(seen) == 240 and len(pool) == 140
    for j in range(24):
        service, a, b, u, v = [pool.pop() for _ in range(5)]
        gates = rng.sample(range(10, 100), 2)
        for side in (0, 1):
            intent = c.intent_case(service, j, side, bool(j//4 % 2), "ignore-last")
            gate = c.json_case([u,v], gates, side, bool(j % 2), "gate")
            op = "larger" if side else "smaller"
            compare = c.item(f"Which number is {op}, {a} or {b}? Give only the number.",
                             "compare", str(max(a,b) if side else min(a,b)))
            for k, row in (("intent", intent), ("gate", gate), ("compare", compare)):
                data[k].append(dict(row, block=j))
    assert len(pool) == 20
    old = {row["prompt"] for rows in c.design().values() for row in rows}
    old.update(row["prompt"] for split in f.panels().values() for rows in split.values() for row in rows)
    prompts = [r["prompt"] for rows in data.values() for r in rows]
    assert len(prompts) == len(set(prompts)) == 1200 and old.isdisjoint(prompts)
    return data


def targets(rows):
    return [r["candidates"].index(r["gold"]) for r in rows]


def plan(seed, rows):
    """All arms see each of the 32 boards once, including all six queries."""
    order = list(range(32))
    Random(seed).shuffle(order)
    rng = Random(92300 + seed)
    false = [v for _ in range(64) for v in rng.choice(PERMS)]
    return [dict(block=b, target=targets(rows[6*b:6*b+6]), shuffle=false[6*b:6*b+6]) for b in order]


def manifest():
    parent = c.locked()
    assert parent == "3d5d0eaa4ba3386bf3f443e9c46b3a479f7227a888639411c93223a44893dbaf"
    sources = ["boards.py", "PROTOCOL.md", "experiment.py", "../diagnosis/live.py",
               "../diagnosis/records/records.sha256", "../fields/verify.py"]
    data = panels()
    return dict(parent=parent, sources={k: f.sha(HERE/k) for k in sources},
                panels={k:f.digest(v) for k,v in data.items()},
                batches={str(s):f.digest(plan(s, data["train"])) for s in SEEDS})


def locked():
    record = f.read(HERE/"freeze.jsonl")
    assert record == manifest()
    return f.digest(record)


if __name__ == "__main__":
    print(f.compact(manifest()))
