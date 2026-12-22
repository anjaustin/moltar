"""Review free answers separately from token scores, then compute the P0 report."""
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics

import replay
from study import fixtures, response, text, validate


def read_free(folder, handset=False, neighbors=False, verb_cases=None):
    trials = {}
    arm_key = "intervene" if verb_cases else "note"
    for i, case in enumerate(verb_cases or fixtures(neighbors)):
        if handset and case["family"]["subject"] != "Arch":
            continue
        repeats = 1 if handset or case["family"]["subject"] != "Arch" else 2
        for block in range(repeats):
            record = json.loads((folder / str(i) / f"{block}.json").read_text())
            arms = validate(case, record)
            assert record["reverse"] == ((i % 2) ^ block)
            for arm, row in arms.items():
                if block:
                    first = trials[i, arm]["observed"]
                    for key in ("ids", "stop", "snapshot", "passages", "prompt", "prompt_hex", "top"):
                        assert first[key] == row[key], (key, i, arm)
                else:
                    answer = response(row["snapshot"], case)
                    digest = hashlib.sha256(answer.encode()).hexdigest()
                    trials[i, arm] = dict(case=case, observed=row, timings=[],
                                          answer=answer, key=f"{i}:{digest}")
                pair = [next(r for r in record["rows"] if r[arm_key] == arm and r["observe"] == t)
                        for t in (0, 1)]
                trials[i, arm]["timings"].append(pair)
    return trials


def blank_reviews(runs):
    unique = {}
    for trials in runs.values():
        for item in trials.values():
            case = item["case"]
            unique[item["key"]] = dict(total=case["total"], other=case["other"],
                                        answer=item["answer"], grade=None)
            if "task" in case:
                unique[item["key"]].update(task=case["task"], docs=case["docs"], question=case["question"])
    return dict(sorted(unique.items(), key=lambda kv: (int(kv[0].split(":")[0]), kv[0])))


def grade(runs, file):
    reviewed = json.loads(file.read_text())
    expected = blank_reviews(runs)
    assert reviewed.keys() == expected.keys()
    for k, v in expected.items():
        row = reviewed[k]
        assert row["grade"] in ("pass", "wrong", "missing", "ambiguous", "refusal")
        assert dict(row, grade=None) == v, k
    for trials in runs.values():
        for item in trials.values():
            item["grade"] = reviewed[item["key"]]["grade"]


def flag(item):
    # Only the actual prompt note supplies the comparator. Never use the
    # fixture's total or a reviewer label to decide whether to raise a flag.
    match = re.search(r"\nTotal: \d+ \+ \d+ = (\d+) ([a-z]+)\.\n", text(item["observed"]))
    assert match
    total, unit = match.groups()
    for claim in re.finditer(rf"\b(\d+) {re.escape(unit)}\b", item["answer"]):
        if int(claim[1]) != int(total):
            return dict(quantity=claim[1], start=claim.start(), end=claim.end())
    return None


def passes(item):
    return item["grade"] == "pass"


def summarize(trials):
    summary = {}
    for note in (1, 0):
        items = {i: v for (i, a), v in trials.items() if a == note}
        arm = dict(grades=collections.Counter(v["grade"] for v in items.values()))
        for held in ("total", "other"):
            groups = collections.defaultdict(list)
            for v in items.values():
                c = v["case"]
                groups[c["family"]["subject"], c[held]].append(v)
            assert all(len(g) == 3 for g in groups.values())
            pairs = [p for g in groups.values() for p in itertools.combinations(g, 2)]
            prompts = [(x["observed"], y["observed"]) for x, y in pairs]
            arm[held + "_held"] = dict(
                triples=len(groups), all_correct=sum(all(map(passes, g)) for g in groups.values()),
                pairs=len(pairs), both_correct=sum(passes(x) and passes(y) for x, y in pairs),
                one_correct=sum(passes(x) != passes(y) for x, y in pairs),
                exact_same_reply=sum(x["answer"] == y["answer"] for x, y in pairs),
                order_changed=sum(x["passages"] != y["passages"] for x, y in prompts),
                length_changed=sum(len(x["prompt"]) != len(y["prompt"]) for x, y in prompts),
                one_token=sum(len(x["prompt"]) == len(y["prompt"]) and x["passages"] == y["passages"]
                              and sum(a != b for a, b in zip(x["prompt"], y["prompt"])) == 1
                              for x, y in prompts))
        summary["note" if note else "no_note"] = arm
    summary["paired"] = collections.Counter(
        ("pass" if passes(trials[i, 0]) else "fail") + "_to_" +
        ("pass" if passes(trials[i, 1]) else "fail") for i in items)
    summary["detector"] = detector(trials)
    return summary


def detector(trials):
    groups = {"flag_wrong": [], "flag_pass": [], "miss": [], "clear_pass": []}
    for (i, note), item in trials.items():
        if not note:
            continue
        category = (("flag_pass" if passes(item) else "flag_wrong") if flag(item)
                    else ("clear_pass" if passes(item) else "miss"))
        groups[category].append(i)
    return groups


def costs(host):
    pairs = [pair for item in host.values() if item["case"]["family"]["subject"] == "Arch"
             for pair in item["timings"]]
    assert len(pairs) == 48
    result = {"pairs": len(pairs), "peak_process_bytes": max(t["rss_bytes"] for p in pairs for t in p)}
    for metric in ("first_ns", "complete_ns", "save_ns"):
        off, on = zip(*[(a[metric], b[metric]) for a, b in pairs])
        differences = [y-x for x, y in zip(off, on)]
        result[metric] = dict(control_median=statistics.median(off), trace_median=statistics.median(on),
                              paired_median=statistics.median(differences), paired_mean=statistics.mean(differences),
                              min=min(differences), max=max(differences),
                              by_order=[statistics.median(b[metric]-a[metric] for a, b in pairs
                                                         if (b["order"] < a["order"]) == first)
                                        for first in (False, True)])
    return result


def preferences(trials, scores):
    result = {}
    for note in (1, 0):
        subset = [s for s in scores if (s["i"], note) in trials and s["note"] == note]
        counts = collections.Counter()
        for s in subset:
            item = trials[s["i"], note]
            counts["cases"] += 1
            counts["same_prefix"] += int(s["same_prefix"])
            counts["global_top"] += int(s["rank"] == 1)
            counts["above_other"] += int(s["difference"] > 0)
            counts["tied_other"] += int(s["difference"] == 0)
            counts["four_way_tie_for_first"] += int(len(s["winners"]) > 1)
            good = s["winners"] == [item["case"]["total"]]
            counts["four_way_correct"] += int(good)
            counts["preferred_but_failed"] += int(good and not passes(item))
            counts["passed_without_preference"] += int(passes(item) and not good)
        result["note" if note else "no_note"] = counts
    return result


def neighbor_pairs(trials, note):
    """Move only the unrelated count, from one below to one above."""
    groups = collections.Counter()
    copies = {"below": [], "above": []}
    indices = sorted(i for i, arm in trials if arm == note)
    assert indices == list(range(len(fixtures(True))))
    for i in indices[::2]:
        low, high = trials[i, note], trials[i+1, note]
        x, y = low["case"], high["case"]
        assert x["family"] == y["family"] and x["other"] + 1 == x["total"] == y["total"] == y["other"] - 1
        a, b = low["observed"], high["observed"]
        assert a["passages"] == b["passages"] and len(a["prompt"]) == len(b["prompt"])
        assert sum(u != v for u, v in zip(a["prompt"], b["prompt"])) == 1
        groups[{(True, True): "both_pass", (False, False): "both_fail",
                (True, False): "lost", (False, True): "gained"}[passes(low), passes(high)]] += 1
        for side, j, item in (("below", i, low), ("above", i+1, high)):
            c = item["case"]
            if re.search(rf"\b{c['other']} {re.escape(c['family']['unit'])}\b", item["answer"]):
                copies[side].append(j)
    return dict(pairs=groups, copies=copies, grades=collections.Counter(
        t["grade"] for (i, arm), t in trials.items() if arm == note))


def neighbor_report(trials, scores):
    result = dict(detector=detector(trials))
    for note, label in ((1, "note"), (0, "no_note")):
        arm = result[label] = neighbor_pairs(trials, note)
        if not scores:
            continue
        arm["preference"] = {verb: preferences(trials, rows)[label] for verb, rows in scores.items()}
        changes = collections.Counter()
        for a, b in zip(scores["has"], scores["contains"]):
            assert (a["i"], a["note"]) == (b["i"], b["note"])
            if a["note"] != note:
                continue
            target = trials[a["i"], note]["case"]["total"]
            changes["rank_improved"] += int(b["rank"] < a["rank"])
            changes["rank_unchanged"] += int(b["rank"] == a["rank"])
            changes["rank_worse"] += int(b["rank"] > a["rank"])
            changes["winner_changed"] += int(a["winners"] != b["winners"])
            changes["gained_correct"] += int(a["winners"] != [target] == b["winners"])
            changes["lost_correct"] += int(a["winners"] == [target] != b["winners"])
        arm["has_to_contains"] = changes
    if scores:
        result["scores"] = scores
    return result


def report(runs, probe):
    result = {}
    for platform, trials in runs.items():
        families = sorted({item["case"]["family"]["subject"] for item in trials.values()})
        result[platform] = {}
        for group in ["all", *families]:
            subset = {k: v for k, v in trials.items() if group in ("all", v["case"]["family"]["subject"])}
            table = summarize(subset)
            if platform == "host" and probe:
                table["preference"] = preferences(subset, probe["scores"])
            result[platform][group] = table
    result["cost_ns"] = costs(runs["host"])
    if probe:
        result["replay"] = probe
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--moto", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--neighbors", action="store_true")
    args = parser.parse_args()
    if args.neighbors and args.moto:
        parser.error("Handset replication only covers Arch")
    runs = {"host": read_free(args.host, neighbors=args.neighbors)}
    if args.moto:
        runs["moto"] = read_free(args.moto, True)
    if args.reviews:
        grade(runs, args.reviews)
        if args.neighbors:
            scores = replay.prefixes(args.host, args.probe) if args.probe else None
            output = neighbor_report(runs["host"], scores)
        else:
            probe = replay.analyse(args.host, args.probe) if args.probe else None
            output = report(runs, probe)
    else:
        output = blank_reviews(runs)
    print(json.dumps(output, indent=2, ensure_ascii=False))
