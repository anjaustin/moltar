"""Fresh, paired correction notices. Only the evaluator knows the current slot."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as e

# Each pair expresses opposite roles in the same two slots.
SEEN = (
    ("moved to {} from {}", "moved from {} to {}"),
    ("has changed its departure to {} from {}", "has changed its departure from {} to {}"),
    ("now leaves at {} and previously left at {}", "previously left at {} and now leaves at {}"),
    ("will now leave at {} but was due at {}", "was due at {} but will now leave at {}"),
)
NEW = (
    ("has been rescheduled to {} from {}", "has been rescheduled from {} to {}"),
    ("currently leaves at {} and originally left at {}", "originally left at {} and currently leaves at {}"),
    ("is due at {} and no longer at {}", "is no longer due at {} but at {}"),
    ("will use {} in place of {}", "had {} replaced by {}"),
)
SPLITS = ("lessons", "familiar", "rewrite")
SOURCES = ("design.py", "engine.py", "liquid.py", "acquire.py", "grade_memory.py", "PROTOCOL.md",
           "../pilot.py", "../tasks.py", "../requirements.txt", "../checkpoint.sha256",
           "../access/freeze.jsonl", "../access/replication.jsonl", "../access/readout.py")


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def history():
    sys.path.insert(0, str(HERE.parent/"access"))
    import displays as d
    import replication as r
    assert r.locked() == "043d670c2314f0dd9d25f323cde2bb851c14e761dc762c96c8a2698cfb7e08c4"
    ids, clocks = set(), set()
    for mod, folder, expected in (
            (d, d.HERE/"records", "076c9e7c9cf843ffab0ac1aaf51b8c61fdc7790523f167cadb8fad8d93e115a5"),
            (r, r.RECORDS, "d97eed84b17d3c8f7f3d5427a3fdee1c32677f85a97487ec74b30b919f6011ec")):
        ledger = folder/"records.sha256"
        assert sha(ledger) == expected
        for line in ledger.read_text().splitlines():
            checksum, name = line.split()
            assert sha(folder/name) == checksum
        for board in mod.panels()[0]:
            ids.update(board["gold"])
            clocks.update(board["times"])
    return ids, clocks


def panels():
    prior, seen = history()
    rng = Random(628454)
    pool = [str(i) for i in range(1000, 10000) if str(i) not in prior]
    rng.shuffle(pool)
    clocks = [[f"{h:02}:{m:02}" for m in range(60) if f"{h:02}:{m:02}" not in seen]
              for h in range(24)]
    for hour in clocks:
        rng.shuffle(hour)
    rows, controls = [], []
    for split in SPLITS:
        for block in range(16 if split == "lessons" else 32):
            bus, other, absent = (pool.pop() for _ in range(3))
            hours = rng.sample(range(24), 4)
            x, y, z, w = [clocks[h].pop() for h in ([hours[0]]*4 if block%2 else hours)]
            values = (x, y)
            if rng.randrange(2):
                values = (y, x)
            first = bool((block//2) % 2)
            for family, pair in enumerate(NEW if split == "rewrite" else SEEN):
                for role, frame in enumerate(pair):
                    for variant in (("base",) if split == "lessons" else ("base", "swap", "stable")):
                        times = values[::-1] if variant == "swap" else values
                        target = f"Bus {bus} {frame.format(*times)}."
                        distractor = f"Bus {other} leaves at {w if variant == 'stable' else z}."
                        evidence = " ".join((target, distractor) if first else (distractor, target))
                        rows.append(dict(split=split, block=block, family=family, role=role,
                                         variant=variant, route=bus, evidence=evidence,
                                         gold=times[role]))
            if split != "lessons":
                a = f"Bus {bus} leaves at {x}."
                b = f"Bus {bus} leaves at {y}."
                c = f"Bus {other} leaves at {y}."
                for route, text, gold in (
                        (bus, a+" "+c, x), (bus, a+" "+a, x), (absent, a+" "+c, "UNKNOWN"),
                        (bus, a+" "+b, "CONFLICT"), (bus, a+f" Bus {bus} moved to {x} from {y}.", "ABSTAIN"),
                        (bus, f"Bus {bus} might leave at {x} or {y}.", "ABSTAIN"),
                        (absent, a+" Dispatch cancelled the next trip.", "ABSTAIN")):
                    controls.append(dict(route=route, evidence=text, gold=gold))
    assert len(rows) == 1664 and len(controls) == 448
    return rows, controls


def request(row):
    case = e.inspect(row["route"], row["evidence"])
    assert isinstance(case, e.Revision)
    return case


def audit_index(row):
    return row["block"] < 2


def manifest():
    if not __debug__:
        raise RuntimeError("assertions required")
    rows, controls = panels()
    prompts = [request(row).prompts() for row in rows]
    assert len({full for full, _ in prompts}) == len(rows)
    return dict(base=e.BASE, sources={name:sha(HERE/name) for name in SOURCES},
                rows=e.digest(rows), controls=e.digest(controls), prompts=e.digest(prompts),
                candidates=e.digest([request(row).options() for row in rows]),
                audit=e.digest([i for i, row in enumerate(rows) if audit_index(row)]))


def locked():
    content = e.compact(manifest())+"\n"
    if content != (HERE/"freeze.jsonl").read_text():
        raise ValueError("P0 design changed")
    return sha(HERE/"freeze.jsonl")


if __name__ == "__main__":
    print(e.compact(manifest()))
