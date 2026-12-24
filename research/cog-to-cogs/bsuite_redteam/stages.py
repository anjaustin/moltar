"""Score the eight archived label questions with and without time reassignment."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def check(exe, case, draft, reverse):
    table, route = case["docs"]
    docs = (route, table) if reverse else (table, route)
    raw = subprocess.check_output([exe, case["question"], *docs, draft], text=True)
    lines = [line.split("\t") for line in raw.splitlines()]
    assert len(lines) == 6
    printed = [(k, 60*int(h)+int(m)) for k, h, m in
               re.findall(r"\b([A-Z]) (?:leaves )?at (\d\d):(\d\d)", table)]
    places = dict(re.findall(r"\b([A-Z]) goes to ([A-Za-z]+)", route))
    assert len(printed) == len(places) == 2
    swapped = table.endswith("reversed.")
    assert swapped or table.endswith("correct.")
    last = case["question"].endswith("last?")
    for omit in (False, True):
        rows = lines[3*omit:3*omit+3]
        for i, (label, minutes) in enumerate(printed):
            effective = printed[1-i][1] if swapped and not omit else minutes
            fields = (label, places[label], minutes, effective, int(swapped), 1 << reverse, 2 >> reverse)
            assert rows[i] == list(map(str, fields))
        order, mask, reason, action, answer = rows[2]
        assert order == str(int(last)) and (mask, reason) == ("3", "supported")
        assert action == ("keep" if draft == answer else "replace")
        yield answer, action


def measure(exe):
    def records(name):
        return list(map(json.loads, (HERE.parent / "verification" / name).read_bytes().splitlines()))

    cases = [c for c in records("cases.jsonl") if c["family"] == "labels"]
    assert [c["i"] for c in cases] == [0, 1, 8, 9, 16, 17, 24, 25]
    answers = {(a["i"], a["platform"]): a for a in records("answers.jsonl")}
    report = {}
    for reverse in (0, 1):
        totals = [Counter(), Counter()]
        correct = [[], []]
        for case in cases:
            i = case["i"]
            host, phone = (answers[i, p] for p in ("host", "phone"))
            assert host["draft"] == phone["draft"] and host["grade"] == phone["grade"]
            rows = list(check(exe, case, host["draft"], reverse))
            assert len(rows) == 2
            for k, (text, action) in enumerate(rows):
                good = text == case["expected"]
                correct[k].append(good)
                totals[k].update(answers=int(good), keeps=int(action == "keep"),
                                 unsupported_keeps=int(action == "keep" and host["grade"] != "C"),
                                 lost=int(host["grade"] == "C" and not good))
        for k, name in enumerate(("intact", "printed_only")):
            flags = correct[k]
            both = sum(a and b for a, b in zip(flags[::2], flags[1::2]))
            misses = [c["i"] for c, ok in zip(cases, flags) if not ok]
            report[f"{'reverse' if reverse else 'forward'}/{name}"] = dict(totals[k], both=both, misses=misses)
    return report


def run(sanitize=False):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for line in (HERE / "stages.sha256").read_text().splitlines():
        digest, path = line.split("  ")
        assert sha256((HERE / path).read_bytes()).hexdigest() == digest, path
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp) / "stages"
        flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"] if sanitize else []
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", *flags,
                        HERE / "stages.c", "-o", exe], check=True)
        return measure(exe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanitize", action="store_true")
    print(json.dumps(run(parser.parse_args().sanitize), sort_keys=True, indent=2))
