"""One new observation file. Never write into the checkpoint or an earlier experiment."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design as d
from design import e
from liquid import Frozen


def collect(checkpoint, dest, audit):
    freeze = d.locked()
    if dest.exists():
        raise FileExistsError(dest)
    rows, _ = d.panels()
    cases = [d.request(row) for row in rows if not audit or d.audit_index(row)]
    with Frozen(checkpoint) as model:
        start = perf_counter()
        records = [model.audit(c) for c in cases] if audit else model.measure(cases)
        elapsed = perf_counter()-start
    assert len(cases) == len(records)
    for case, record in zip(cases, records):
        e.observe(case, record)
    header = dict(base=e.BASE, freeze=freeze, audit=audit, seconds=elapsed,
                  device=model.meta["device"], python=model.meta["python"],
                  system=model.meta["system"], revision=model.meta["revision"])
    with dest.open("x") as stream:
        for item in [header, *records]:
            print(e.compact(item), file=stream)
    print(len(records), "requests;", round(elapsed, 2), "seconds; parameters unchanged")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    collect(args.checkpoint, args.dest, args.audit)
