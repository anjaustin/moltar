"""Extra synthetic teaching events. The before/after timetable supplies the verification."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panels as d
from panels import e, p0, r

PATH = d.HERE/"reviews.jsonl"
# (route, departure before the change, departure after the change).
# These IDs and clocks are outside the panels, controls and calibration requests.
CHANGES = (
    ("9783", "17:13", "19:44"), ("1848", "19:02", "16:34"),
    ("5448", "13:13", "19:40"), ("7742", "11:10", "02:27"),
    ("1652", "16:07", "17:54"), ("8432", "19:31", "17:56"),
    ("2380", "17:43", "18:25"), ("6854", "22:11", "07:18"),
    ("2847", "19:47", "20:40"), ("8599", "23:29", "13:42"),
    ("6546", "07:37", "22:26"), ("3999", "19:22", "07:59"),
)


def examples():
    for i, (bus, old, current) in enumerate(CHANGES):
        clause = (f"had {old} replaced by {current}" if i < 6 else
                  f"has replaced {old} with {current}")
        yield r.inspect(bus, f"Bus {bus} {clause}."), current


def header():
    return dict(base=e.BASE, script=p0.d.sha(__file__), source=e.digest(CHANGES),
                parent=p0.d.sha(d.HERE/"freeze.jsonl"))


def collect(checkpoint, dest):
    from measure import Reader
    d.locked()
    if dest.exists():
        raise FileExistsError(dest)
    with Reader(checkpoint) as model:
        records = [model(case) for case, _ in examples()]
    with dest.open("x") as out:
        for record in (header(), *records):
            print(e.compact(record), file=out)


def extend(memory, path=PATH):
    head, *records = map(json.loads, path.read_bytes().splitlines())
    if head != header() or len(records) != len(CHANGES):
        raise ValueError("incompatible teaching records")
    for (case, actual), record in zip(examples(), records):
        memory = memory.learn(case, record, actual)
    return memory


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, default=PATH)
    args = parser.parse_args()
    if args.checkpoint:
        collect(args.checkpoint, args.file)
    bank = extend(d.history()[0], args.file)
    print(len(bank.lessons), e.digest(bank.snapshot()), len(e.compact(bank.snapshot()))+1, "bytes")
