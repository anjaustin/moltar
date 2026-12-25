"""Score sealed handset replies and separate the reader's direct and later effects."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_access import HERE, check, expected, trials
from prefix import ABSENT, SHORT, build, digest, files, labels, load, normalize, replies, save, score
from score_direct import Evidence, compare, evaluate, evidence
from recount import model

NORMAL = "p2-0-answer"
ALL = "p2-15-answer"
RESET = "reset-0"


def sealed(b, out):
    meta = check(b, out)
    setup, record, clean = [load(out/name) for name in ("setup.json", "recorded.json", "cleanup.json")]
    assert setup["frozen"] == digest(out/"frozen.json") and record["setup"] == digest(out/"setup.json")
    assert record["logs"] == files(out/"logs") and set(record["logs"]) == expected(meta["lessons"])
    assert clean["absent"] and not (out/"owner.json").exists()
    assert clean["removed"] == {**meta["staged"], **record["logs"]}
    assert all(clean["before"][k] == clean["after"][k] for k in ("identity", "links", "names", "config"))
    assert clean["before"]["identity"] == ["2000", "devonn", "34"]
    for cmd, event in zip(meta["commands"], record["readings"], strict=True):
        assert cmd == event["cmd"] and event["elapsed_ns"] > 0 and event["peak_kib"] > 0
        assert event["state"]["Thermal Status"] == "0" and event["state"]["BatteryLevelLow"] == "false"
    logs = record["logs"]
    old = load(HERE.parent/"results.json")["receipt"]["logs"]
    for suffix in (".model", ".bin", ".credit"):
        assert logs["t2"+suffix] == old["single"+suffix]
    assert logs["p2-0.model"] == old["compact.model"]
    assert logs[NORMAL+".bin"] == old["compact-normal.bin"] == logs["fixed-base.bin"] == logs["cells-0.bin"]
    assert logs[ALL+".bin"] == logs["cells-15.bin"]
    assert logs[RESET+".bin"] == old["compact-reset.bin"] == logs["reset-15.bin"] == logs["p2-31-current.bin"]
    assert logs["raw-0.bin"] == old["single-normal.bin"]
    return meta, dict(frozen=setup["frozen"], setup=record["setup"], recorded=digest(out/"recorded.json"),
                      cleanup=digest(out/"cleanup.json"), files=len(logs), removed=len(clean["removed"]))


def outcomes(path, groups, passages):
    turns, stream = [], replies(path)
    for group, (lines, targets) in zip(groups, passages, strict=True):
        for j, ((_, gold, _), at) in enumerate(zip(group, targets, strict=True)):
            selected, recall, cycle, positions, words = next(stream)
            assert not recall and cycle == ABSENT and len(positions) == 1
            assert words == [lines[selected][positions[0]]]
            turns.append((normalize(words[0]) == gold, selected == at, gold not in SHORT,
                          selected, tuple(words), True, j == 0))
    assert next(stream, None) is None and len(turns) == 7983
    return turns


def delta(new, old):
    c = compare(new, old)
    stories = []
    for a, b in zip(new, old, strict=True):
        if a[6]:
            assert a == b
            stories.append(0)
        if a[3] == b[3]:
            assert a[4] == b[4]
        stories[-1] += a[0]-b[0]
    assert len(stories) == 500 and sum(stories) == c["exact_gained"]-c["exact_lost"]
    c["stories_better"] = sum(x > 0 for x in stories)
    c["stories_worse"] = sum(x < 0 for x in stories)
    return c


def partitions(normal, reset, new):
    counts = Counter()
    for a, z, n in zip(normal, reset, new, strict=True):
        if not a[6]:
            counts[("neither", "lost", "gained", "both")[2*a[0]+z[0]]] += n[0]
    return counts


def assess(b, out):
    meta, receipt = sealed(b, out)
    logs = out/"logs"
    groups = labels(b)
    rows = build.dataset(b, "validation")
    passages = [(Evidence(r["story"]).lines, list(evidence(r))) for r in rows]
    known = {r["story"] for r in build.dataset(b, "train", answers=False)}
    pair, = load(HERE.parents[1]/"results.json")["witness"]["examples"]
    offset = sum(map(len, groups[:pair["story"]-1]))
    watch = [offset+j-1 for j in pair["turns"]]
    results, stored = {}, {}
    first_names = [NORMAL, RESET, ALL, "fixed", "raw-0", "raw-15"]
    cases = list(trials(meta["lessons"]))
    for name, _, _ in sorted(cases, key=lambda t: first_names.index(t[0]) if t[0] in first_names else 10):
        path = logs/(name+".bin")
        raw = score(path, groups)
        turns = outcomes(path, groups, passages)
        if name in first_names:
            original, check_turns = evaluate(rows, replies(path), known, name)
            assert all(raw[k] == original[k] for k in ("turns", "exact", "cycle", "complete"))
            assert raw["content"] == original["content_exact"] and turns == check_turns
        assert raw["exact"] == sum(t[0] for t in turns)
        raw["evidence"] = sum(t[1] for t in turns)
        raw["later"] = sum(t[0] and not t[6] for t in turns)
        item = dict(totals=raw)
        if name.startswith(("p2-", "reset-", "cells-")) or name == "fixed":
            item["change"] = delta(turns, stored.get(NORMAL, turns))
            item["example"] = [dict(sentence=turns[i][3]+1, hit=turns[i][0]) for i in watch]
            if RESET in stored:
                item["correct_by_previous_result"] = partitions(stored[NORMAL], stored[RESET], turns)
        if name in first_names or name.endswith("-0-answer"):
            stored[name] = turns
        elif name.endswith("-15-answer"):
            item["change"] = delta(turns, stored[name.replace("-15-answer", "-0-answer")])
        results[name] = item
    assert len(results) == len(cases)
    original, changed, fixed, reset = (stored[k] for k in (NORMAL, ALL, "fixed", RESET))
    results[RESET]["correct_by_previous_result"] = partitions(original, reset, reset)
    results[NORMAL]["correct_by_previous_result"] = partitions(original, reset, original)
    assert results[RESET]["correct_by_previous_result"]["lost"] == 34
    assert results[NORMAL]["correct_by_previous_result"]["gained"] == 15
    results["raw-15"]["change"] = delta(stored["raw-15"], stored["raw-0"])
    # The two changed runs cannot diverge until a different word has
    # actually been fed back: the four prior-dependent votes are shared.
    diverged = False
    for old, step, loop in zip(original, fixed, changed, strict=True):
        if old[6]:
            diverged = False
        if not diverged:
            assert step == loop
        diverged |= old[4] != loop[4]
    cohort, totals = [], Counter()
    for row in meta["lessons"]:
        t = row["turn"]
        before, after = (results[f"p{t}-{k}-answer"] for k in (0, 15))
        source, target = (model(logs/f"p{t}-{k}.model")[2] for k in (0, 15))
        change = after["change"]
        net = after["totals"]["exact"]-before["totals"]["exact"]
        assert net == change["exact_gained"]-change["exact_lost"]
        totals["better" if net > 0 else "worse" if net < 0 else "same"] += 1
        totals["before"] += before["totals"]["exact"]
        totals["after"] += after["totals"]["exact"]
        totals["gained"] += change["exact_gained"]
        totals["lost"] += change["exact_lost"]
        totals["unchanged_files"] += digest(logs/f"p{t}-0-answer.bin") == digest(logs/f"p{t}-15-answer.bin")
        cohort.append(dict(**row, before=before["totals"]["exact"], after=after["totals"]["exact"],
                           attention=source["attention"], combined=target["attention"], net=net))
    assert (meta, receipt) == sealed(b, out)
    return dict(receipt=receipt, inputs=meta["pins"], scorer=digest(Path(__file__)),
                passes=len(cases), turns=sum(r["totals"]["turns"] for r in results.values()),
                feedback=delta(changed, fixed), cohort=cohort, aggregate=totals, results=results)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB score_access.py BUILD_ROOT CAPTURE NEW_RESULT")
    root, folder, dest = [Path(p).resolve() for p in sys.argv[1:]]
    summary = assess(root, folder)
    save(dest, summary)
    for key in (NORMAL, "fixed", ALL, RESET):
        item = summary["results"][key]
        print(key, item["totals"]["exact"], item["correct_by_previous_result"], item["example"])
    print(summary["aggregate"], digest(dest))
