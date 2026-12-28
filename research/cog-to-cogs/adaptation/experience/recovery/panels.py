"""P1 assignment, fresh test data and pre-inference manifest."""
from functools import lru_cache
from pathlib import Path
from random import Random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recover as r
from recover import e
import grade_memory as p0

N = 24
PANELS = ("familiar", "rewrite", "new")
ADDITIONAL = (
    ("has shifted to {} from {}", "has shifted from {} to {}"),
    ("now departs at {} instead of {}", "used to depart at {} but now departs at {}"),
    ("departs at {} and no longer leaves at {}", "no longer leaves at {} and departs at {}"),
    ("will use {} as a replacement for {}", "has replaced {} with {}"),
)
SOURCES = ("panels.py", "recover.py", "measure.py", "evaluate.py", "PLAN.md",
           "../freeze.jsonl", "../records/records.sha256", "../results.jsonl")


@lru_cache(maxsize=1)
def history():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    for path, expected in (
            ("../freeze.jsonl", "7f902dfb339924afa0dfeba69d05f7f82f4eaf723cd43aaa80ca2a3c65fe17a9"),
            ("../records/records.sha256", "ebb0ddba2e979f2e8c8bcdb33b15c8d2a1ea01609dc0d7ff32e6f28ed77d26d7"),
            ("../results.jsonl", "9fee60fabcbcee950353cbd3d5792425c354f6bd1e8580d796d1ff66a53762ec")):
        assert p0.d.sha(HERE/path) == expected
    rows, controls, signals, _ = p0.load()
    memory = p0.teach(rows, signals)
    assert e.digest(memory.snapshot()) == "6be6acd1868a48f325bb0d5ccd9a381e898e9459725997ea7639639155530288"
    ids, times = map(set, p0.d.history())
    for row in rows+controls:
        times.update(e.CLOCK.findall(row["evidence"]))
        ids.update(re.findall(r"\b[0-9]{3,4}\b", row["evidence"]))
        ids.add(row["route"])
    for bus, a, b in r.PROBES:
        assert bus not in ids and a not in times and b not in times and a != b
        ids.add(bus)
        times.update((a, b))
    return memory, ids, times


def cases():
    _, used, previous = history()
    rng = Random(210973)
    buses = [str(v) for v in range(1000, 10000) if str(v) not in used]
    rng.shuffle(buses)
    minutes = [[f"{h:02}:{m:02}" for m in range(60) if f"{h:02}:{m:02}" not in previous]
               for h in range(24)]
    for hour in minutes:
        rng.shuffle(hour)
    rows, guards = [], []
    for panel, families in zip(PANELS, (p0.d.SEEN, p0.d.NEW, ADDITIONAL)):
        for block in range(N):
            bus, other, absent = (buses.pop() for _ in range(3))
            available = [h for h in range(24) if len(minutes[h]) >= 4]
            hours = rng.sample(available, 4)
            a, b, x, y = [minutes[h].pop() for h in (hours if block%2 == 0 else hours[:1]*4)]
            if rng.randrange(2):
                a, b = b, a
            for family, twins in enumerate(families):
                for role, phrase in enumerate(twins):
                    for variant, left, right, distractor in (
                            ("base", a, b, x), ("swap", b, a, x), ("stable", a, b, y)):
                        target = f"Bus {bus} {phrase.format(left, right)}."
                        irrelevant = f"Bus {other} leaves at {distractor}."
                        body = " ".join((target, irrelevant) if block%4 < 2 else (irrelevant, target))
                        rows.append(dict(panel=panel, block=block, family=family, role=role,
                                         variant=variant, route=bus, body=body, gold=(left, right)[role]))
            one = f"Bus {bus} leaves at {a}."
            two = f"Bus {bus} leaves at {b}."
            other_line = f"Bus {other} leaves at {x}."
            revision = f"Bus {bus} moved from {a} to {b}."
            extra = f"Bus {bus} has shifted to {a} from {b}."
            for query, body, expected in (
                    (bus, one+" "+other_line, a), (bus, one+" "+one, a),
                    (absent, one+" "+other_line, "UNKNOWN"), (bus, one+" "+two, "CONFLICT"),
                    (bus, revision+" "+one, "ABSTAIN"), (bus, extra+" "+one, "ABSTAIN"),
                    (bus, revision+" "+revision, "ABSTAIN"), (bus, extra+" "+extra, "ABSTAIN"),
                    (bus, f"Bus {bus} leaves at the earlier of {a} and {b}.", "ABSTAIN"),
                    (bus, f"Bus {bus} may leave at {a} instead of {b}.", "ABSTAIN"),
                    (bus, revision+" Cancelled.", "ABSTAIN"),
                    (bus, extra+" Cancelled.", "ABSTAIN"),
                    (absent, one+" Subject to confirmation.", "ABSTAIN"),
                    (bus, f"Bus {bus} moved from {a} to 25:00.", "ABSTAIN"),
                    (bus, f"Bus {bus} moved from {a} to {a}.", "ABSTAIN"),
                    (bus, f"Bus {bus} has replaced {a} with {b} if approved.", "ABSTAIN")):
                guards.append((query, body, expected))
    assert len(rows) == 1728 and len(guards) == 1152
    return rows, guards


def parse(row):
    case = r.inspect(row["route"], row["body"])
    assert isinstance(case, e.Revision)
    return case


def manifest():
    rows, guards = cases()
    parsed = list(map(parse, rows))
    probes = [r.synthetic(pattern, *spec) for pattern in sorted(r.FORMS) for spec in r.PROBES]
    assert {r.form(x) for x in parsed} == r.FORMS
    assert len({e.structure(c) for c in probes}) == len(r.FORMS) == 24
    assert len(set(c.prompts()[0] for c in parsed)) == len(rows)
    return dict(sources={s:p0.d.sha(HERE/s) for s in SOURCES}, base=e.BASE,
                lessons=e.digest(history()[0].snapshot()), rows=e.digest(rows), guards=e.digest(guards),
                requests=e.digest([(c.prompts(), c.options(), r.exchanged(c).prompts()[1])
                                   for c in parsed]),
                probes=e.digest([(c.prompts()[1], r.exchanged(c).prompts()[1], c.options()[1])
                                 for c in probes]),
                audit=e.digest([i for i,row in enumerate(rows) if row["block"] < 2]))


def locked():
    path = HERE/"freeze.jsonl"
    if e.compact(manifest())+"\n" != path.read_text():
        raise ValueError("P1 design changed")
    return p0.d.sha(path)


if __name__ == "__main__":
    print(e.compact(manifest()))
