"""Offline audit of P2 training, complete token sequences and paired outcomes."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cases
import tasks

PANELS = ("dev", "transfer", "retention")
RECORDS = HERE / "records"
POLICIES = ("frozen", *cases.ARMS)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load_json(folder, name):
    return json.loads((folder / (name + ".jsonl")).read_bytes())


def sequence(row, ids, pieces, limit):
    assert 0 < len(ids) <= limit and tasks.EOS not in ids[:-1]
    assert all(type(x) is int and 0 <= x < 65536 for x in ids)
    ended = ids[-1] == tasks.EOS
    assert ended or len(ids) == limit
    assert pieces[str(tasks.EOS)] == "<|im_end|>"
    content = ids[:-1] if ended else ids
    text = "".join(pieces[str(i)] for i in content)
    return dict(ids=ids, text=text, grade=tasks.score(row, text, ended), repeated=tasks.repeated(content))


def check_setup(folder):
    screen = load_json(folder, "calibration")
    profile = load_json(folder, "profile")
    meta = screen["meta"]
    assert cases.locked() == meta["freeze"] == profile["freeze"]
    assert meta["dtype"] == "bfloat16" and meta["parameters"] == 354483968
    assert meta["runtime"] == sha(HERE / "runtime.py") and profile["probe"] == sha(HERE / "probe.py")
    assert meta["revision"] == "9921cd4d82c0e3986887aa4b376f9446729ef8a3"
    assert all(sha(HERE.parent / name) == h for name, h in meta["sources"].items())
    assert meta["packages"] == dict(line.split("==") for line in
                                   (HERE.parent / "requirements.txt").read_text().splitlines()
                                   if line and not line.startswith("#"))
    assert meta["files"] == {name: h for h, name in (line.split() for line in
                            (HERE.parent / "checkpoint.sha256").read_text().splitlines())}
    assert screen["selected"] == cases.choose(screen["screen"])
    assert len(screen["screen"]) == 3
    for v, block in enumerate(screen["screen"]):
        rows = cases.panel("calibration", dict.fromkeys(cases.FAMILIES, v))
        assert len(block) == len(rows)
        for group, r in zip(block, rows):
            assert len(group) == 4
            for x in group:
                assert x["i"] == r["i"] and x["grade"] == tasks.score(r, x["text"], x["ids"][-1] == tasks.EOS)
    greedy = profile["greedy"]
    profile_rows = cases.panel("profile", screen["selected"])
    assert len(greedy) == len(profile_rows)
    for r, x in zip(profile_rows, greedy):
        assert x["i"] == r["i"] and x["grade"] == tasks.score(r, x["text"], x["ids"][-1] == tasks.EOS)
    blocks = profile["blocks"]
    assert blocks == [2, 5, 8, 10, 12, 14]
    assert profile["modules"] == [f"model.layers.{b}.self_attn.{q}_proj" for b in blocks for q in ("v", "out")]
    scores = [a+b for a, b in zip(profile["scores"]["a"], profile["scores"]["g"])]
    chosen = sorted(blocks[i] for i in sorted(range(6), key=lambda i: -scores[i])[:2])
    assert chosen == profile["selected"]
    assert len(profile["maps"]) == len(cases.SEEDS) * len(cases.ARMS)
    alternatives = [[a, b] for a in blocks for b in blocks if a < b and [a, b] != chosen]
    for seed in cases.SEEDS:
        for arm in cases.ARMS:
            info = profile["maps"][f"{arm}.{seed}"]
            assert info["blocks"] == (Random(seed).choice(alternatives) if arm.startswith("A7") else chosen)
            assert info["rank"] == 16 and all(0 <= x <= 1.00001 for x in info["capture"])
            assert 0 <= info["overlap"] <= 1.00001 and len(info["projection"]) == 64
    return screen, profile


def check_probes(folder, profile):
    probes = load_json(folder, "probes")
    audit = load_json(folder, "audit")
    assert audit["source"] == sha(HERE / "audit.py")
    assert audit["fixed_shape_exact"] and audit["cross_policy_zero"] and audit["replay_exact"]
    assert probes["profile"] == sha(folder / "profile.jsonl")
    assert len(probes["diagnostic"]) == 64
    labels = [x["grade"] == "correct" for x in profile["greedy"]]
    for name in ("a", "g", "diagnostic"):
        vectors = probes[name]
        assert all(len(x) == 192 and all(map(math.isfinite, x)) for x in vectors)
        if name == "diagnostic":
            continue
        # Recompute site selection directly from the stored activations and gradients.
        assert len(vectors) == len(labels) == 96
        for j, stored in enumerate(profile["scores"][name]):
            distances = []
            for begin in (0, 48):
                groups = [[], []]
                for i in range(begin, begin + 48):
                    v = vectors[i][32*j:32*(j+1)]
                    norm = max(1e-12, math.sqrt(sum(x*x for x in v)))
                    groups[labels[i]].append([x/norm for x in v])
                if all(groups):
                    a, b = [[sum(x)/len(x) for x in zip(*g)] for g in groups]
                    distances.append(sum((x-y)**2 for x, y in zip(a, b)))
            assert math.isclose(sum(distances), stored, rel_tol=1e-6, abs_tol=1e-11)


def check_compatibility(folder):
    record = load_json(folder, "compatibility")
    assert record["source"] == sha(HERE / "compatibility.py")
    assert record["fit"] == sha(folder / "fit-101-0.jsonl")
    assert record["rows"] == [0, 1, 2, 3, 16, 17, 18, 19]
    assert set(record["results"]) == {"A3.101", "A6.101"}
    for entry in record["results"].values():
        storage = entry["storage"]
        assert storage["total_bytes"] == sum(storage["files"].values())
        assert storage["files"]["adapter_model.safetensors"] >= (28672 + 1024 + 16) * 4
        assert entry["greedy_exact"] and .99 < entry["cosine"] < 1.00001
        assert 0 <= entry["rms_logits"] <= entry["max_logits"] <= .25


def intervention(folder, profile):
    record = load_json(folder, "intervention")
    assert record["plan"] == sha(HERE / "INTERVENTION.md")
    assert record["source"] == sha(HERE / "intervene.py")
    assert record["probes"] == sha(folder / "probes.jsonl")
    assert record["keys"] == {name: x["projection"] for name, x in profile["maps"].items()}
    assert record["norm"] == .05 and len(record["reference"]) == 64
    assert all(math.isfinite(x) and x <= 0 for x in record["reference"])
    assert set(record["shifts"]) == set(record["keys"].values())
    for shifts in record["shifts"].values():
        assert set(shifts) == {"linear", "plus", "minus"}
        for field, changes in shifts.items():
            assert len(changes) == 64 and all(map(math.isfinite, changes))
            if field != "linear":
                assert all(x + y <= 1e-6 for x, y in zip(changes, record["reference"]))
    summary = {}
    for arm in cases.ARMS:
        samples = [record["shifts"][record["keys"][f"{arm}.{seed}"]] for seed in cases.SEEDS]
        summary[arm] = {}
        for family, span in (("sum", slice(32)), ("bind", slice(32, 64)), ("all", slice(None))):
            values = {d: mean(x for sample in samples for x in sample[d][span])
                      for d in ("linear", "plus", "minus")}
            values["midpoint"] = (values["plus"] + values["minus"]) / 2
            summary[arm][family] = values
    return summary


def check_training(rows, record, seed):
    ids = list(range(len(rows)))
    Random(seed).shuffle(ids)
    assert len(record["steps"]) == len(record["norms"]) == 4
    assert record["seconds"] > 0 and len(record["vectors"]) == 64
    stats = {}
    for name, steps, norm in zip(record["names"], record["steps"], record["norms"]):
        assert len(steps) == 16 and abs(norm - .6) < 1e-5
        count = Counter()
        for j, step in enumerate(steps):
            assert step["i"] == ids[4*j:4*j+4] and len(step["ids"]) == 4
            if j == 0:
                assert step["ids"] == record["steps"][0][0]["ids"]
            hits = []
            for i, group in zip(step["i"], step["ids"]):
                assert len(group) == 4
                grades = [sequence(rows[i], x, record["pieces"], 2)["grade"] for x in group]
                hits.append(grades.count("correct"))
                count["mixed"] += 0 < hits[-1] < 4
                count[rows[i]["family"]] += 0 < hits[-1] < 4
                count["correct"] += hits[-1]
                count["limit"] += grades.count("limit")
            assert hits == step["hits"] and math.isfinite(step["gradient"]) and step["gradient"] >= 0
            if not any(0 < n < 4 for n in hits):
                assert step["gradient"] == 0
            count["nonzero"] += step["gradient"] > 0
            required = .6 * (j+1) / 16 if count["nonzero"] else 0
            assert abs(step["norm"] - required) < 1e-6
        stats[name] = count
    return stats


def load(folder=RECORDS, *, sealed=True):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if sealed:
        hashes = {name: h for h, name in (line.split() for line in (folder / "records.sha256").read_text().splitlines())}
        assert hashes == {p.name: sha(p) for p in folder.glob("*.jsonl")}
    screen, profile = check_setup(folder)
    check_probes(folder, profile)
    check_compatibility(folder)
    intervention(folder, profile)
    panels = {split: cases.panel(split) for split in PANELS}
    data = [r for block in panels.values() for r in block]
    train = cases.panel("train", screen["selected"])
    outputs, logs = {}, {}
    meta = dict(freeze=profile["freeze"], trial=sha(HERE / "trial.py"), profile=sha(folder / "profile.jsonl"))

    def decode(record, results):
        assert all(record[k] == v for k, v in meta.items())
        assert set(results) == set(cases.MODES)
        assert all(len(block) == len(data) for block in results.values())
        return {key: [sequence(r, ids, record["pieces"], 8) for r, ids in zip(data, block)]
                for key, block in results.items()}

    base = load_json(folder, "baseline")
    assert base["zero_exact"]
    outputs["frozen"] = decode(base, base["ids"])
    for seed in cases.SEEDS:
        first = None
        for group in (0, 1):
            key = f"{seed}-{group}"
            fit = load_json(folder, "fit-" + key)
            record = load_json(folder, "eval-" + key)
            assert all(fit[k] == val for k, val in meta.items())
            assert record["names"] == fit["names"] and len(record["names"]) == len(record["ids"]) == 4
            assert record["fit"] == sha(folder / f"fit-{key}.jsonl")
            logs.update(check_training(train, fit, seed))
            if first is None:
                first = fit["steps"][0][0]["ids"]
            assert first == fit["steps"][0][0]["ids"]
            for name, result in zip(record["names"], record["ids"]):
                assert name not in outputs and name.endswith(f".{seed}")
                outputs[name] = decode(record, result)
    assert set(logs) == set(profile["maps"]) == set(outputs) - {"frozen"}
    return data, outputs, logs


def scope(rows, split):
    if split == "all":
        return list(range(len(rows)))
    families = cases.PLAN[split][2] if split in PANELS else [split]
    idx = [j for j, r in enumerate(rows) if r["family"] in families]
    assert idx and len(idx) % 2 == 0
    return idx


def block(outputs, arm, seed, greedy=False):
    runs = outputs[arm if arm == "frozen" else f"{arm}.{seed}"]
    return [runs["greedy"]] if greedy else [runs["sample1"], runs["sample2"]]


def stats(rows, outputs, split, arm, greedy=False):
    idx = scope(rows, split)
    per_seed = []
    for seed in cases.SEEDS:
        n = Counter()
        samples = block(outputs, arm, seed, greedy)
        for sample in samples:
            for j in idx:
                n[sample[j]["grade"]] += 1
                n["repeated"] += sample[j]["repeated"]
            for j in idx[::2]:
                both = sample[j]["grade"] == sample[j+1]["grade"] == "correct"
                n["pairs"] += both
                n["changed" if rows[j]["change"] else "unchanged"] += both
                n["same"] += rows[j]["change"] and sample[j]["text"] == sample[j+1]["text"]
        total = len(idx) * len(samples)
        completed = total - n["limit"]
        per_seed.append(dict(n, accuracy=n["correct"] / total,
                             conditional=n["correct"] / completed if completed else None,
                             completion=1-n["limit"]/total, pairs=n["pairs"]/len(samples),
                             hits=n["correct"]/len(samples)))
    return per_seed


def contrast(rows, outputs, split, arm, reference, greedy=False, draws=0):
    idx = scope(rows, split)
    strata = {}
    for pair, j in enumerate(idx[::2]):
        strata.setdefault((rows[j]["family"], rows[j]["change"]), []).append(pair)
    delta, repaired, lost, changed = [], 0, 0, 0
    for seed in cases.SEEDS:
        values = [0] * len(idx)
        a, b = block(outputs, arm, seed, greedy), block(outputs, reference, seed, greedy)
        for left, right in zip(a, b):
            for i, k in enumerate(idx):
                d = int(left[k]["grade"] == "correct") - int(right[k]["grade"] == "correct")
                values[i] += d
                repaired += d == 1
                lost += d == -1
                changed += left[k]["ids"] != right[k]["ids"]
        delta.append([x+y for x, y in zip(values[::2], values[1::2])])
    scale = 100 / (len(idx) * len(a))
    gains = [sum(v) * scale for v in delta]
    result = dict(median=median(gains), seeds=gains, repaired=repaired, lost=lost, changed=changed)
    if draws:
        rng = Random(48133)
        sample = []
        for _ in range(draws):
            indices = rng.choices(range(len(delta)), k=len(delta))
            pairs = [i for group in strata.values() for i in rng.choices(group, k=len(group))]
            sample.append(median(sum(delta[s][j] for j in pairs) for s in indices) * scale)
        sample.sort()
        result["interval"] = [sample[math.ceil(q * draws)-1] for q in (.025, .975)]
    return result


def decision(rows, outputs):
    primary = contrast(rows, outputs, "transfer", "A6", "A3", draws=10000)
    criteria = {"transfer": primary["median"] >= 3, "lower": primary["interval"][0] > 0}
    for name, split, ref in (("frozen", "transfer", "frozen"), ("random", "transfer", "A7-random"),
                             ("greedy", "transfer", "A3"), ("dev", "dev", "A3"),
                             ("retention", "retention", "frozen")):
        d = contrast(rows, outputs, split, "A6", ref, name == "greedy")["median"]
        criteria[name] = d >= -2 if name == "retention" else d > 0
    return primary, criteria


def choices(rows, outputs, split, arm, greedy):
    """Identify which input position supplied the predicted integer, if any."""
    counts = Counter()
    idx = scope(rows, split)
    seeds = cases.SEEDS[:1] if arm == "frozen" else cases.SEEDS
    for seed in seeds:
        for replies in block(outputs, arm, seed, greedy):
            for i in idx:
                options = list(map(str, rows[i]["fields"]))
                answer = replies[i]["text"].strip()
                if answer in options and replies[i]["grade"] in ("correct", "wrong"):
                    counts["abcd"[options.index(answer)]] += 1
                else:
                    counts["other"] += 1
    return counts


def detail(rows, outputs):
    for split in ("sum", "bind", "extreme", "rule", "copy", "prior", "all"):
        print(split, "sampled then greedy, pooled across training seeds; frozen counted once")
        for arm in POLICIES:
            summary = []
            for greedy in (False, True):
                runs = stats(rows, outputs, split, arm, greedy)
                if arm == "frozen":
                    runs = runs[:1]
                n = {k: sum(x.get(k, 0) for x in runs) for k in
                     ("correct", "limit", "invalid", "repeated", "changed", "unchanged", "same")}
                total = len(scope(rows, split)) * len(runs) * (1 if greedy else 2)
                summary.append((n["correct"], total, n["limit"], n["invalid"], n["repeated"],
                                n["changed"], n["unchanged"], n["same"]))
            print(arm, *summary)
    for split in ("extreme", "rule"):
        print(split, "answer source (a, b, c, d, other), sampled then greedy")
        for arm in POLICIES:
            sources = [choices(rows, outputs, split, arm, greedy) for greedy in (False, True)]
            print(arm, *[tuple(c[k] for k in ("a", "b", "c", "d", "other")) for c in sources])
    print("A6 sampled repairs vs frozen: did any other frozen decode already pass?")
    for panel in PANELS:
        counts = Counter()
        for seed in cases.SEEDS:
            for m in ("sample1", "sample2"):
                for j in scope(rows, panel):
                    before = outputs["frozen"][m][j]
                    after = outputs[f"A6.{seed}"][m][j]
                    if before["grade"] != "correct" and after["grade"] == "correct":
                        success = any(v[j]["grade"] == "correct" for v in outputs["frozen"].values())
                        counts["seen" if success else "unseen"] += 1
        print(panel, counts)
    for split in (*PANELS, "extreme", "rule"):
        for reference in ("frozen", "A3", "A4", "A5-high", "A7-random", "A7-guided"):
            for greedy in (False, True):
                print(split, "greedy" if greedy else "sampled", "A6 vs", reference,
                      contrast(rows, outputs, split, "A6", reference, greedy))
    for arm in cases.ARMS:
        if arm != "A3":
            print("Transfer vs A3", arm, contrast(rows, outputs, "transfer", arm, "A3", draws=10000))
    for split, ref, greedy in (("dev", "A3", False), ("transfer", "A3", True),
                               ("retention", "frozen", False)):
        print(split, "greedy" if greedy else "sampled", "A6 vs", ref,
              contrast(rows, outputs, split, "A6", ref, greedy, draws=10000))


def training_summary(folder, logs):
    for arm in cases.ARMS:
        total = sum((logs[f"{arm}.{seed}"] for seed in cases.SEEDS), Counter())
        print(arm, "training", dict(total))
    fits = [load_json(folder, f"fit-{seed}-{g}") for seed in cases.SEEDS for g in (0, 1)]
    evals = [load_json(folder, f"eval-{seed}-{g}") for seed in cases.SEEDS for g in (0, 1)]
    actual = [x for run in fits for x in run["norms"]]
    print("Final weight norm range", min(actual), max(actual))
    for stage, runs in (("fit", fits), ("eval", evals)):
        seconds = [run["seconds"] for run in runs]
        print(stage, "four-arm batch seconds, median", median(seconds), "sum across concurrent jobs", sum(seconds))
    print("Profile seconds", load_json(folder, "profile")["seconds"])


def export(folder, stream):
    """One record per evaluation reply. The frozen baseline appears just once."""
    rows, outputs, _ = load(folder)
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("policy", "seed", "mode", "panel", "index", "family", "pair", "change",
                     "prompt", "answer", "ids", "reply", "grade", "repeated"))
    panels = {fam: panel for panel in PANELS for fam in cases.PLAN[panel][2]}
    for name, modes in outputs.items():
        arm, _, seed = name.partition(".")
        for mode, block in modes.items():
            for row, reply in zip(rows, block):
                writer.writerow((arm, seed, mode, panels[row["family"]], row["i"], row["family"],
                                 row["i"] // 2, row["change"], row["prompt"], row["answer"],
                                 cases.compact(reply["ids"]), reply["text"], reply["grade"], reply["repeated"]))


def report(folder, verbose=False):
    rows, outputs, logs = load(folder)
    print("Verified", len(logs), "runs,", len(logs)*256, "training draws,", len(outputs)*len(rows)*3, "evaluation replies")
    print("Training", sum(logs.values(), Counter()))
    if verbose:
        training_summary(folder, logs)
        print("Intervention: changes in log probability, nats")
        for arm, scores in intervention(folder, load_json(folder, "profile")).items():
            for family, values in scores.items():
                print(arm, family, {k: round(v, 6) for k, v in values.items()})
        print("Per arm: correct, total, limit, invalid, repeated, both changed targets correct,"
              " both unchanged targets correct, identical on changed targets")
        detail(rows, outputs)
    for split in PANELS:
        print(split, "median pass@1 %, complete pairs, greedy pass@1 %, greedy pairs")
        for arm in POLICIES:
            values = []
            for greedy in (False, True):
                a = stats(rows, outputs, split, arm, greedy)
                values += [round(100 * median(x["accuracy"] for x in a), 3), median(x["pairs"] for x in a)]
            print(arm, *values)
    for ref in ("frozen", "A3", "A7-random", "A7-guided"):
        print("A6 vs", ref, contrast(rows, outputs, "transfer", "A6", ref, draws=10000))
    _, criteria = decision(rows, outputs)
    print("Proceed" if all(criteria.values()) else "Stop", criteria)


def seal(folder):
    """Pin one complete run, never replace an existing ledger."""
    load(folder, sealed=False)
    names = {"audit", "baseline", "calibration", "compatibility", "intervention", "probes", "profile"}
    names.update(f"{stage}-{seed}-{group}" for seed in cases.SEEDS
                 for stage in ("fit", "eval") for group in (0, 1))
    assert {p.stem for p in folder.glob("*.jsonl")} == names
    with (folder / "records.sha256").open("x") as out:
        for f in sorted(folder.glob("*.jsonl")):
            print(sha(f), f.name, sep="  ", file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?", type=Path, default=RECORDS)
    parser.add_argument("--seal", action="store_true", help="write hashes for a new run after validation")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--detail", action="store_true", help="include family, pair, completion and repair counts")
    output.add_argument("--csv", action="store_true", help="write every graded evaluation to stdout")
    args = parser.parse_args()
    if args.seal:
        seal(args.records)
    if args.csv:
        export(args.records, sys.stdout)
    else:
        report(args.records, args.detail)
