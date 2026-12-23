"""Retrospective reader regressions. No model calls or writes to past studies."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess as sp
import sys

BASE = Path(__file__).resolve().parents[1]
TOOL = Path(sys.argv[1]).resolve() if __name__ == "__main__" else None


def ledger(name):
    return list(map(json.loads, (BASE/(name + ".jsonl")).read_bytes().splitlines()))


@lru_cache(None)
def evaluate(question, docs, draft):
    fields = ["d"+d for d in docs]
    raw = sp.check_output([TOOL, question, draft, *fields], text=True)
    reason, decision, mask, answer = raw.rstrip("\n").split("\t")
    assert 0 <= int(mask) < 1 << len(docs)
    if decision == "keep":
        assert answer == draft and reason == "supported"
    return reason, decision, answer


def both_orders(question, docs, draft):
    result = evaluate(question, tuple(docs), draft)
    assert evaluate(question, tuple(reversed(docs)), draft) == result
    return result


def buses():
    # Build the key independently, using clock strings in chronological order.
    # The full four-field sets are unique on host; exclude replicated phone rows.
    questions = {x["task"]: x["question"] for x in ledger("relations/turns")}
    for filename in ("relations/turns", "relations/transfer", "challenge/cases", "challenge/labels"):
        count = Counter()
        for x in ledger(filename):
            if x.get("platform", "host") != "host":
                continue
            docs = x["docs"]
            form = x.get("form", x.get("kind"))
            if filename == "challenge/labels":
                b = x["bus"]
                actual = both_orders(x["question"], docs, x["answer"])
                assert actual[0] == "supported" and actual[2] == f"Bus {b} leaves at {x['times'][x['pos']]}."
                count[actual[1]] += 1
                continue
            route = next(d for d in docs if d.startswith("Bus "))
            places = dict(re.findall(r"([KM]) goes to (\w+)", route))
            assert set(places) == set("KM")
            table = next(d for d in docs if d != route)
            if filename == "relations/turns":
                pairs = [(x["task"], x["answer"])]
                if form == "ordinary":
                    hour = ("09", "11")[x["bits"][0]]
                    minutes = ("08", "24", "47") if hour == "09" else ("12", "31", "53")
                    times = {b: hour+":"+minutes[i] for b, i in zip("KM", x["bits"][1:3])}
                elif form == "correction":
                    # Both panels move M from before K to after K.
                    times = {"K": "early", "M": "late"}
            else:
                pairs = x["replies"].items()
                clocks = x.get("clocks", ["14:06", "14:42"])
                flipped = bool(x["bits"][0]) ^ (form == "reversed")
                times = dict(zip("KM", reversed(clocks) if flipped else clocks))
            for task, draft in pairs:
                reason, action, answer = both_orders(questions[task], docs, draft)
                count[action] += 1
                if form in ("unknown", "missing", "tie", "conflict"):
                    expected = "unknown" if form == "missing" else form
                    assert reason == expected and action == "qualify" and not re.search(r"\b[KM]\b|:\d\d", answer)
                    continue
                if task.startswith("time"):
                    b = task[-1]
                    expected = f"Bus {b} leaves at {times[b]}."
                elif task.startswith("route"):
                    b = task[-1]
                    expected = f"Bus {b} goes to {places[b]}."
                else:
                    order = task.split("_")[-1]
                    b = (min if order == "first" else max)(times, key=times.get)
                    expected = (f"The destination of the bus leaving {order} is {places[b]}."
                                if task.startswith("dest") else f"Bus {b} leaves {order}.")
                assert reason == "supported" and answer == expected, (filename, table, task, expected, answer)
        print(filename, sum(count.values()), count)


def inventories():
    count = Counter()
    for x in ledger("remedy"):
        reason, action, answer = both_orders(x["question"], x["docs"], x["draft"])
        count[action] += 1
        targets = x["target"]
        assert reason == (targets["total"] if isinstance(targets.get("total"), str) else "supported")
        clauses = answer.rstrip(".").split(". ")
        assert len(clauses) == len(targets)
        for k, value in targets.items():
            clause = next(s for s in clauses if f" {k}" in s)
            if value == "unknown":
                assert "cannot be determined" in clause and not re.search("[0-9]", clause)
            elif value == "conflict":
                assert "conflict" in clause and not re.search("[0-9]", clause)
            else:
                assert list(map(int, re.findall("[0-9]+", clause))) == [value]
    print("remedy", sum(count.values()), count)


def breadth():
    count = Counter()
    for x in ledger("natural"):
        result = both_orders(x["question"], x["docs"], x["answers"]["model"])
        count[result[1], x["grades"]["model"]] += 1
        if result[1] != "defer":
            print(x["i"], x["target"], "|", result[2])
    print("natural", sum(count.values()), count)
    mixed = Counter()
    for x in ledger("manifold"):
        reason, action, answer = both_orders(x["question"], x["docs"], x["draft"])
        mixed[action, x["grade"]] += 1
        if action != "defer":
            assert "monthly fee" in x["question"]
            if x["target"].startswith("$"):
                assert reason == "supported" and answer.endswith(x["target"]+".")
            else:
                assert reason == "unknown" and "unknown" in answer
    print("manifold", sum(mixed.values()), mixed)


def tours():
    for name in ("june/june", "july/july"):
        count = Counter()
        for x in ledger(name):
            lang = x["language"]
            reason, action, answer = both_orders(lang["question"], x["docs"], lang["answer"])
            if x.get("arm") == "word":
                assert (reason, action) == ("source", "defer")
            else:
                rule = next(d for d in x["docs"] if d.startswith("The tour"))
                values = {kind: label for label, kind in re.findall(r"(\w+) on (even|odd) dates", rule)}
                expected = values["odd" if x["day"] % 2 else "even"]
                assert reason == "supported" and answer == f"Today's tour is in {expected}."
            count[action] += 1
        print(name, sum(count.values()), count)


if __name__ == "__main__":
    assert __debug__
    buses()
    inventories()
    breadth()
    tours()
