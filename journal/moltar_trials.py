"""Emit the resolver test stream or check complete output files, including citations."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import sys


INSIDE = "cabinet temperature inside degc"
ADJACENT = "cabinet temperature beside degc"
MAPS = "maps temperature lab degc"


def case(label, key, rows, expected, pinned=None, version="v1"):
    committed = rows if pinned is None else pinned
    data = "v1\n" + "".join(row + "\n" for row in sorted(committed))
    header = f"{version} {sha256(data.encode('ascii')).hexdigest()} {key}"
    line = "\t".join([header, *rows]) + "\n"
    out = expected if expected == "ERROR" else header + " " + expected
    return label, line.encode("ascii"), (out + "\n").encode("ascii")


def examples():
    """Explicit decisions; no retrieval, scorer, model, or natural-language labels."""
    outside = f"1 {ADJACENT} -7 0"
    inside = f"2 {INSIDE} -4 0"
    yield case("empty", INSIDE, [], "UNKNOWN - -")
    yield case("beside", INSIDE, [outside], "UNKNOWN - -")
    yield case("different request", ADJACENT, [outside], "ANSWER -7 1")
    yield case("both sensors", INSIDE, [outside, inside], "ANSWER -4 2")
    yield case("ambiguous", "cabinet temperature ? degc", [outside, inside], "CLARIFY - -")
    yield case("ambiguous subject", "? temperature inside degc", [inside], "CLARIFY - -")
    yield case("another office", "ferry count daily each", ["1 marina count daily each 55 0"],
               "UNKNOWN - -")
    duration = "1 maps duration lab min 2880 0"
    yield case("wrong relation", MAPS, [duration], "UNKNOWN - -")
    yield case("duration", "maps duration lab min", [duration], "ANSWER 2880 1")
    old, new = f"2 {MAPS} -12 0", f"3 {MAPS} -18 2"
    yield case("prior", MAPS, [duration, old], "ANSWER -12 2")
    yield case("correction", MAPS, [new, duration, old], "ANSWER -18 3")
    yield case("read prior again", MAPS, [old, duration], "ANSWER -12 2")
    yield case("chain", MAPS, [old, new, f"4 {MAPS} 0 3"], "ANSWER 0 4")
    yield case("fork", MAPS, [old, new, f"4 {MAPS} -21 2"], "CONFLICT - 3,4")
    yield case("agree", MAPS, [old, f"11 {MAPS} -12 0"], "ANSWER -12 2,11")
    yield case("independent", MAPS, [old, f"4 {MAPS} -18 0"], "CONFLICT - 2,4")

    prefix = [inside] + [f"{i} {ADJACENT} -7 0" for i in range(3, 7)]
    agrees = prefix + [f"7 {INSIDE} -4 0"]
    differs = prefix + [f"7 {INSIDE} -3 0"]
    yield case("sixth agrees", INSIDE, agrees, "ANSWER -4 2,7")
    yield case("sixth disagrees", INSIDE, differs, "CONFLICT - 2,7")
    yield case("missing sixth", INSIDE, prefix, "ERROR", pinned=differs)
    yield case("wrong revision", INSIDE, agrees, "ERROR", pinned=differs)
    yield case("edited value", MAPS, [old.replace("-12", "-20")], "ERROR", pinned=[old])
    yield case("chat inserted", MAPS, [old, f"4 {MAPS} 5 0"], "ERROR", pinned=[old])
    yield case("unknown policy", MAPS, [old], "ERROR", version="v2")
    yield case("invalid request unit", "maps temperature lab degf", [old], "ERROR")
    yield case("noncanonical request", "MAPS temperature lab degc", [old], "ERROR")
    yield case("incomplete request", "maps temperature lab", [old], "ERROR")
    for label, rows in [
            ("duplicate", [old, old]), ("colliding ID", [old, inside]),
            ("missing predecessor", [new]), ("self", [f"2 {MAPS} 1 2"]),
            ("cycle", [f"2 {MAPS} 1 3", new]), ("cross subject", [inside, new]),
            ("cross scope", [outside, f"2 {INSIDE} -7 1"]),
            ("cross relation", [duration, f"2 {MAPS} 4 1"]),
            ("wrong source unit", [old.replace("degc", "degf")]),
            ("wrong source type", [old, "assistant: it is 30 degrees"]),
            ("unbound claim", ["1 ? temperature lab degc 5 0"]),
            ("negative count", ["1 marina count daily each -1 0"]),
            ("id zero", [f"0 {MAPS} -1 0"]), ("negative id", [f"-1 {MAPS} -1 0"]),
            ("negative parent", [f"1 {MAPS} 11 -1"]),
            ("damaged unrelated record", [old, "3 unknown length lab m ? 0"])]:
        yield case(label, MAPS, rows, "ERROR")
    for bad in ("-0", "+7", "02", "2147483648", "-2147483649", "4.5", "NaN", ""):
        yield case("bad value " + repr(bad), MAPS, [f"1 {MAPS} {bad} 0"], "ERROR")
    for value in ("-2147483648", "2147483647"):
        yield case("boundary " + value, MAPS, [f"1 {MAPS} {value} 0"], f"ANSWER {value} 1")
    for n in (10, 100, 1000, 4096, 4097):
        rows = [f"{i} {INSIDE} -7 0" for i in range(1, n)] + [f"{n} {INSIDE} -3 0"]
        result = "CONFLICT - " + ",".join(map(str, range(1, n+1))) if n <= 4096 else "ERROR"
        yield case(f"scale {n}", INSIDE, rows, result)


def exhaustive():
    """All four-record backward reference graphs, two values, and all physical orders."""
    for parents in product(range(1), range(2), range(3), range(4)):
        leaves = sorted(set(range(1, 5)) - set(parents))
        cites = ",".join(map(str, leaves))
        for values in product((-7, 0), repeat=4):
            rows = [f"{i+1} {INSIDE} {v} {parents[i]}" for i, v in enumerate(values)]
            live = {values[i-1] for i in leaves}
            status = f"ANSWER {live.pop()}" if len(live) == 1 else "CONFLICT -"
            for ordered in permutations(rows):
                yield case("permutation", INSIDE, ordered, status + " " + cites)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, nargs="+", help="compare files with expected bytes")
    args = parser.parse_args()
    tests = [*examples(), *exhaustive()]
    data = b"".join(line for _, line, _ in tests)
    if not args.check:
        sys.stdout.buffer.write(data)
        return
    expected = b"".join(out for _, _, out in tests)
    counts = Counter(out.split()[6] if out != b"ERROR\n" else b"ERROR" for _, _, out in tests)
    print("cases", len(tests), "permutations", sum(k == "permutation" for k, _, _ in tests))
    print("decisions", {key.decode(): n for key, n in counts.items()})
    print("input", len(data), "bytes", sha256(data).hexdigest())
    for path in args.check:
        actual = path.read_bytes()
        if actual != expected:
            lines = actual.splitlines(keepends=True)
            for i, (label, _, want) in enumerate(tests):
                if i >= len(lines) or lines[i] != want:
                    raise SystemExit(f"{path}: row {i+1} ({label}) expected {want[:200]!r}, "
                                     f"got {lines[i][:200] if i < len(lines) else None!r}")
            raise SystemExit(f"{path}: unexpected trailing output")
        print("PASS", path.name, len(actual), "bytes", sha256(actual).hexdigest())


if __name__ == "__main__":
    main()
