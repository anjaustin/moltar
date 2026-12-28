"""Live or replayed departure decisions with a checked, counterfactual second reading."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import d, e, p0, r
import reviews
import verified
import withdrawal


def seed():
    bank = reviews.extend(d.history()[0])
    if e.digest(bank.snapshot()) != "80fc2b722afd1d91dca43e4a2bb1bbb7f2ac5adcb61a333292f6293432ac606b":
        raise ValueError("changed teaching records")
    return bank


def calibration():
    """Load only the fixed synthetic probe scores, never fresh evaluation requests."""
    path = ev.RECORDS/"probes.jsonl"
    if p0.d.sha(path) != "122ec539f077288bfdfe646c21ec19505deabf75749238e63ccb390d5a53ae1b":
        raise ValueError("damaged calibration")
    header, raw = map(json.loads, path.read_bytes().splitlines())
    if (header["job"] != "probes" or header["base"] != e.BASE or
            header["freeze"] != p0.d.sha(d.HERE/"freeze.jsonl")):
        raise ValueError("incompatible calibration")
    return ev.probe_votes(raw)


def report(outcome):
    final, before = outcome.decision, outcome.previous
    info = dict(status=final.status, time=final.time, reason=final.reason, sources=final.sources)
    if outcome.support:
        info.update(previous=before.reason, probe_votes=dict(zip(("first", "second"), outcome.support)),
                    first_minus_second=outcome.gap)
    elif before.votes:
        info["votes"] = dict(zip(e.ACTIONS, before.votes))
    return info


def replay(args):
    rows, _, records, raw, _, _ = ev.load()
    memory, probes = d.history()[0], ev.probe_votes(raw)
    updated = seed()

    def example(i):
        row, record = rows[i], records[i]
        case = d.parse(row)
        choices, result = ev.run(case, record, probes, memory)
        checked = withdrawal.direct(memory, case.route, case.body)
        final = verified.decide(updated, case.route, case.body, lambda _: record["original"],
                                lambda _: record["swapped"], probes)
        return dict(index=i, panel=row["panel"], route=case.route, evidence=case.body,
                    full=choices["full"], focused=choices["focused"], p0=choices["original"],
                    same_syntax=choices["baseline"],
                    p1=report(result), checked=report(r.Outcome(checked, checked) if checked else result),
                    with_feedback=report(final), expected=row["gold"])

    if args.command == "show":
        if not 0 <= args.index < len(rows):
            raise ValueError(f"choose a row from 0 to {len(rows)-1}")
        return example(args.index)
    # Exposed examples selected for illustration: swap, deferral and systematic error.
    return [example(i) for i in (90, 91, 597, 1164)]


def live(args):
    case = r.inspect(args.route, args.evidence)
    if isinstance(case, e.Decision) and args.command == "ask":
        return report(r.Outcome(case, case))
    memory = e.Memory.load(args.memory) if args.memory else seed()
    if args.command == "ask":
        direct = verified.direct(memory, args.route, args.evidence)
        if direct is not None:
            return report(r.Outcome(direct, direct))
        if args.model is None:
            missing = e.Decision("ABSTAIN", "no model signals", (case.line,))
            return report(r.Outcome(missing, missing))
    else:
        if not isinstance(case, e.Revision) or args.verified not in (*case.clocks, "ABSTAIN"):
            raise ValueError("verify a local clock or ABSTAIN on one revision")
        if args.out.exists():
            raise FileExistsError(args.out)
    from measure import Reader
    with Reader(args.model) as reader:
        if args.command == "ask":
            return report(verified.decide(memory, args.route, args.evidence,
                                          reader, reader.focused, calibration()))
        updated = memory.learn(case, reader(case), args.verified)
    updated.save(args.out)
    return dict(lessons=len(updated.lessons), snapshot=e.digest(updated.snapshot()))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="replay a changed pair and any remaining failure modes")
    commands.add_parser("show", help="inspect one fresh record").add_argument("index", type=int)
    commands.add_parser("seed", help="save the default 140 lessons").add_argument(
        "--out", type=Path, required=True)
    for cmd in ("ask", "teach"):
        sub = commands.add_parser(cmd)
        sub.add_argument("route")
        sub.add_argument("evidence")
        sub.add_argument("--memory", type=Path, help="P0-compatible bank (default: 140 verified lessons)")
        sub.add_argument("--model", type=Path, required=cmd == "teach", help="pinned local checkpoint")
        if cmd == "teach":
            sub.add_argument("--verified", required=True)
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "seed":
            memory = seed()
            memory.save(args.out)
            result = dict(lessons=len(memory.lessons), snapshot=e.digest(memory.snapshot()))
        else:
            result = replay(args) if args.command in ("demo", "show") else live(args)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, AssertionError) as err:
        parser.error(f"{type(err).__name__}: {err}")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
