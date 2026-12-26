"""Reanalyse the fixed Moltar archive. Python 3.9+, no packages or checkpoints."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile


ARCHIVE = "5a4c98c2bd357d650f2ed658d9a386c41aea8655b0f55a6ae151b3ec4aacc56a"


def action(margin, model):
    if margin < model["defer_min"]:
        return "abstain"
    if margin > model["defer_max"]:
        return "select"
    return "defer"


def replay(row, model):
    """Use only ordered shadow candidates for a request that already succeeded."""
    return route(row["shadow"]["body"]["evidence"]["candidates"], model)


def route(candidates, model):
    if not candidates:
        return "bypass", None
    doc, score = max(candidates, key=lambda pair: pair[1])  # first on ties
    decision = action(score, model)
    return decision, doc if decision == "select" else None


def copy_number(text):
    # Deliberately weak counterfactual for these signed-integer fixtures only.
    numbers = re.findall(r"[-+]?[0-9]+", text)
    return str(int(numbers[0])) if len(numbers) == 1 else "UNKNOWN"


def evaluate(rows, model):
    """Separate the effect of literal copying from refusing to answer on deferral."""
    outcomes = []
    for row in rows:
        _, doc = replay(row, model)
        ordinary = row["off"]["body"]
        filtered = row["filter"]["body"]
        generated = filtered["response"].strip()
        literal = copy_number(row["docs"][doc]) if doc is not None else None
        answers = dict(ordinary=ordinary["response"].strip(), filtered=generated,
                       copy_first=copy_number(row["docs"][ordinary["passage_ids"][0]]),
                       generate_selected=generated if doc is not None else "UNKNOWN",
                       copy_keep_fallback=literal if doc is not None else generated,
                       copy_selected=literal if doc is not None else "UNKNOWN")
        outcomes.append((row["expected"], answers))
    report = {}
    for key in outcomes[0][1]:
        present = [answer[key] == str(expected) for expected, answer in outcomes if expected is not None]
        absent = [answer[key] == "UNKNOWN" for expected, answer in outcomes if expected is None]
        pairs = None
        if len(present) == len(absent):
            assert [row["item"] for row in rows if row["expected"] is None] == [
                row["item"] for row in rows if row["expected"] is not None]
            pairs = sum(all(v) for v in zip(present, absent))
        report[key] = dict(exact=sum(present)+sum(absent), supported_exact=sum(present),
                           absent_exact=sum(absent), pairs_both=pairs)
    return report


def compare_subsets(groups, model):
    """Enumerate possible same-question indices from the stored per-passage scores."""
    def run(subset, device):
        # Stable descending order: the row number supplies the ascending ID tie-break.
        top = sorted(subset, key=lambda i: -subset[i][device][0])[:5]
        decision = route([(i, subset[i][device][1]) for i in top], model)
        return top, decision

    counts = Counter(questions=len(groups), action_changes=0, selection_changes=0)
    for rows in groups.values():
        for n in range(1, len(rows)+1):
            for indices in combinations(rows, n):
                subset = {i: rows[i] for i in indices}
                h, a = run(subset, 0)
                p, b = run(subset, 1)
                counts["subsets"] += 1
                counts["first_changes"] += h[0] != p[0]
                counts["ranked_list_changes"] += h != p
                counts["membership_changes"] += set(h) != set(p)
                counts["action_changes"] += a[0] != b[0]
                counts["selection_changes"] += a[1] != b[1]
                counts["different_lists_on_deferral"] += a[0] == b[0] == "defer" and h != p
    return counts


def compare_vectors(rows, vectors, model, subsets=False):
    """Apply the same host-fitted projection to both platforms' recorded vectors."""
    def margin(v):
        assert len(v) == len(model["weight"])+1 and all(map(math.isfinite, v))
        score = model["bias"]
        for w, x in zip(model["weight"], v[1:]):
            score += w*x
        return math.floor(1000*score)

    assert len(vectors) == len(rows)
    groups = defaultdict(dict)
    raw_diffs, differences, changed = 0, [], 0
    for i, (row, phone) in enumerate(zip(rows, vectors)):
        host = row["features_with_score"]
        raw_diffs += host[0] != phone[0]
        a, b = margin(host), margin(phone)
        assert a == math.floor(row["margins"]["projection"]*1000)
        differences.append(abs(a-b))
        changed += action(a, model) != action(b, model)
        groups[row["question"]][i] = ((host[0], a), (phone[0], b))
    result = dict(rows=len(rows), maxsim_differences=raw_diffs,
                  margin_differences=sum(d > 0 for d in differences),
                  largest_gap_in_thousandths=max(differences), action_changes=changed)
    if subsets:
        result["recombined"] = compare_subsets(groups, model)
    return result


def measure(z):
    def load(name):
        return json.loads(z.read("moltar-evidence/"+name))

    host = load("final/host.json") + load("transfer-host.json")
    phone = load("final/phone.json") + load("transfer-phone.json")
    repeat = load("repeat/answers.json") + load("repeat/transfer.json")
    assert len(host) == len(phone) == len(repeat) == 100
    model = load("final/fit.json")["model"]
    lo, hi = model["defer_min"], model["defer_max"]
    assert [action(m, model) for m in (lo-1, lo, hi, hi+1)] == [
        "abstain", "defer", "defer", "select"]
    tie = [(1, hi+1), (2, hi+1)]
    assert route(tie, model) == ("select", 1) and route(tie[::-1], model) == ("select", 2)
    same_repeat = same_phone = same_candidates = same_route = checked = 0
    mismatches = []
    for a, b, c in zip(host, phone, repeat):
        assert all(a[k] == b[k] == c[k] for k in ("item", "edit", "question", "docs"))
        for mode in ("off", "shadow", "filter"):
            same_repeat += a[mode]["body"] == c[mode]["body"]
            same_phone += a[mode]["body"] == b[mode]["body"]
            h, p = a[mode]["body"], b[mode]["body"]
            if h != p:
                assert h.keys() == p.keys() and [k for k in h if h[k] != p[k]] == ["response"]
                mismatches.append(dict(question=a["question"], mode=mode,
                                       host=h["response"], phone=p["response"]))
        same_candidates += a["shadow"]["body"]["evidence"] == b["shadow"]["body"]["evidence"]
        same_route += replay(a, model) == replay(b, model)
        for row in (a, b):
            d, winner = replay(row, model)
            f = row["filter"]["body"]
            assert f["evidence"]["decision"] == d
            assert f["evidence"]["candidates"] == row["shadow"]["body"]["evidence"]["candidates"]
            if d == "select":
                assert f["passage_ids"] == [winner]
            elif d == "abstain":
                assert f["finish_reason"] == "abstain" and not f["passage_ids"]
            else:
                assert row["off"]["body"] == {k: v for k, v in f.items() if k != "evidence"}
            checked += 1
    results = dict(repeated_host_bodies=same_repeat, cross_device_bodies=same_phone,
                   mismatches=mismatches,
                   bodies_per_comparison=3*len(host), matching_candidate_reports=same_candidates,
                   matching_routes=same_route, replay_checks=checked,
                   actions=Counter(replay(r, model)[0] for r in host))
    cases = load("final/cases.json")
    for split in ("test", "reserve"):
        table = z.read("moltar-evidence/phone-"+split+".tsv").decode().splitlines()
        assert table[0] == "a39bcd6e1a98e506"
        results[split] = compare_vectors([r for r in cases if r["split"] == split],
                                         [list(map(float, line.split())) for line in table[1:]],
                                         model, subsets=split == "test")
    for name, start, end in (("challenge", 0, 60), ("transfer", 76, 100)):
        results[name] = evaluate(host[start:end], model)
        assert results[name] == evaluate(phone[start:end], model)
    return results


def check_recall(executable, mismatches):
    """Feed the two recorded wordings through separate, disposable native sessions."""
    sample = mismatches[0]
    assert all(all(row[k] == sample[k] for k in ("host", "phone", "question")) for row in mismatches)
    snapshots = {}
    report = {}
    with tempfile.TemporaryDirectory() as folder:
        for device in ("host", "phone"):
            path = Path(folder)/device
            reply = sample[device]
            output = subprocess.check_output([executable, path, sample["question"], reply])
            turn, text = output.split(b"\n", 1)
            assert turn == b"0" and text.decode() == reply
            snapshots[device] = path.read_bytes()
            report[device] = dict(recalled_id=int(turn), reply_bytes=len(text),
                                  session_bytes=len(snapshots[device]))
    assert snapshots["host"] != snapshots["phone"]
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O; the verification uses assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--recall-probe", type=Path, help="compiled moltar_recall.c on the host")
    args = parser.parse_args()
    archive = args.archive
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE:
        raise SystemExit("Expected moltar-evidence-eb11543.zip, SHA-256 "+ARCHIVE)
    with ZipFile(archive) as z:
        result = measure(z)
    if args.recall_probe:
        result["host_recall"] = check_recall(args.recall_probe.resolve(), result["mismatches"])
    print(json.dumps(result, indent=2, sort_keys=True))
