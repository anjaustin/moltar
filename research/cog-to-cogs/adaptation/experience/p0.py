"""Run a live decision, replay an archived request, or add explicit feedback."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e


def report(result):
    data = asdict(result)
    data["votes"] = dict(zip(e.ACTIONS, result.votes))
    return data


def archived(args):
    import grade_memory as g
    rows, _, records, _ = g.load()
    memory = e.Memory.load(args.memory) if args.memory else g.teach(rows, records)
    if args.command == "seed":
        memory.save(args.out)
        return dict(lessons=len(memory.lessons), snapshot=e.digest(memory.snapshot()))

    def replay(i):
        r = rows[i]
        case = g.d.request(r)
        signals = records[i]
        trace = e.observe(case, signals)
        result = memory.decide(case.route, case.body, lambda _:signals)
        return dict(index=i, route=case.route, evidence=case.body, decision=report(result),
                    expected=r["gold"], preferences={
                        name:case.clocks[j] if j is not None else None
                        for name, j in zip(e.ACTIONS[:2], trace.actions())})

    if args.command == "show":
        if not 0 <= args.index < len(rows):
            raise ValueError(f"index must be between 0 and {len(rows)-1}")
        return replay(args.index)
    # Worked examples selected after grading: a reversal, repair and refusal.
    first = rows[128]
    cold = e.Memory().decide(first["route"], first["evidence"])
    examples = []
    for i in (128, 131, 904, 1406):
        item = replay(i)
        decision = item["decision"]
        examples.append(dict(index=i, evidence=item["evidence"], route=item["route"],
                             preferred=item["preferences"], answer=decision["time"] or decision["status"],
                             reason=decision["reason"], expected=item["expected"]))
    return dict(lessons=len(memory.lessons), before_first_lesson=cold.status, replay=examples)


def live(args):
    memory = e.Memory.load(args.memory) if args.memory else e.Memory()

    def measure(case):
        from liquid import Frozen
        with Frozen(args.model) as model:
            return model(case)

    if args.command == "ask":
        return report(memory.decide(args.route, args.evidence, measure if args.model else None))
    case = e.inspect(args.route, args.evidence)
    if not isinstance(case, e.Revision) or args.verified not in (*case.clocks, "ABSTAIN"):
        raise ValueError("feedback must verify one of two local times or ABSTAIN")
    if args.out.exists():
        raise FileExistsError(args.out)
    updated = memory.learn(case, measure(case), args.verified)
    updated.save(args.out)
    return dict(lessons=len(updated.lessons), snapshot=e.digest(updated.snapshot()))


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, help_text in (
            ("demo", "replay a reversal, a repair and a refusal"),
            ("show", "inspect a recorded request and its decision"),
            ("seed", "write the 128 verified teaching examples to a new snapshot"),
            ("ask", "ask for a bus's current departure"),
            ("teach", "add an independently verified outcome to a new snapshot")):
        p = sub.add_parser(cmd, help=help_text)
        if cmd in ("ask", "teach", "show"):
            p.add_argument("--memory", type=Path, help="read this snapshot")
        else:
            p.set_defaults(memory=None)
        if cmd in ("ask", "teach"):
            p.add_argument("route")
            p.add_argument("evidence")
            p.add_argument("--model", type=Path, required=cmd == "teach",
                           help="pinned local BF16 checkpoint directory")
        if cmd == "show":
            p.add_argument("index", type=int, help="zero-based row number")
        if cmd in ("seed", "teach"):
            p.add_argument("--out", type=Path, required=True, help="new snapshot (never overwritten)")
        if cmd == "teach":
            p.add_argument("--verified", required=True, help="confirmed HH:MM or ABSTAIN")
    args = parser.parse_args()
    try:
        result = live(args) if args.command in ("ask", "teach") else archived(args)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, AssertionError) as err:
        parser.error(f"{type(err).__name__}: {err}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
