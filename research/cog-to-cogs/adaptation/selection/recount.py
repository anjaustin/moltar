"""Verify the full experiment and compare paired changes without model dependencies."""
from argparse import ArgumentParser
from functools import lru_cache
from math import exp, fsum, isfinite, log
from pathlib import Path
from random import Random
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boards as b
from boards import f
from verify import check_ids, grades

RECORDS = b.HERE/"records"
FILES = ["baseline", "audit", *(f"{job}-{seed}" for seed in b.SEEDS for job in ("fit", "replay", "eval"))]
METHODS = ("rank", "joint", "greedy")


def ledger(folder):
    paths = [folder/(k+".jsonl") for k in sorted(FILES)]
    assert set(paths) == set(folder.glob("*.jsonl"))
    return "".join(f"{f.sha(path)}  {path.name}\n" for path in paths)


def read(folder, key, header):
    record = f.read(folder/(key+".jsonl"))
    assert all(record[k] == value for k,value in header.items())
    return record


def check_training(record, rows):
    assert record["seconds"] > 0
    assert len(record["steps"]) == 32 and re.fullmatch("[a-f0-9]{64}", record["vectors"])
    assert len(record["norms"]) == 4 and all(abs(x-.6)<1e-5 for x in record["norms"])
    for j,(step,item) in enumerate(zip(record["steps"], b.plan(record["seed"], rows))):
        assert all(step[k] == value for k,value in item.items())
        assert all(len(step[k]) == 4 for k in ("norms", "length", "objective"))
        assert all(abs(x-.6*(j+1)/32) < 1e-6 for x in step["norms"])
        assert all(isfinite(x) and x > 0 for x in step["length"])
        assert all(len(v) == 6 and all(isfinite(x) and x <= 0 for x in v) for v in step["objective"])
        assert re.fullmatch("[a-f0-9]{64}", step["gradient"])
        if j == 0:
            assert step["objective"][1] == step["objective"][3]
    return f.digest({key:value for key,value in record.items() if key != "seconds"})


def check_first_step(record, frozen):
    """Independently reconstruct every initial objective, before any update."""
    step = record["steps"][0]
    i = 6*step["block"]
    scores = frozen["train"]["scores"][i:i+6]
    errors = []
    for arm, values in zip(b.ARMS,step["objective"]):
        targets = step["shuffle" if arm == "shuffled" else "target"]
        for row, label, observed in zip(scores,targets,values):
            if arm == "reference":
                expected = row[label]/4
            else:
                high = max(row)
                expected = row[label] - high - log(fsum(exp(x-high) for x in row))
            errors.append(abs(expected-observed))
    assert len(errors) == 24 and max(errors) < 1e-5
    return max(errors)


def check_options(data, labels, pieces):
    assert set(labels) == {"train", *b.CORE}
    assert pieces["7"] == "<|im_end|>"
    for key, groups in labels.items():
        assert len(groups) == len(data[key])
        for row, ids in zip(data[key], groups):
            assert len(ids) == 3
            for seq, text in zip(ids, row["candidates"]):
                check_ids(seq)
                assert len(seq) == 4 and seq[-1] == 7
                assert [pieces[str(t)] for t in seq[:-1]] == [text[:2], ":", text[-2:]]


def winner(scores):
    best = max(scores)
    return scores.index(best) if scores.count(best) == 1 else None


def assignment(matrix):
    """Use only one display's 3 x 3 score matrix. No knowledge of the right mapping."""
    assert len(matrix) == 3 and all(len(row) == 3 for row in matrix)
    sums = [fsum(row[j] for row,j in zip(matrix, perm)) for perm in b.PERMS]
    best = winner(sums)
    return b.PERMS[best] if best is not None else (None,)*3


def rank(rows, values):
    assert len(values) == len(rows) and len(rows)%3 == 0
    for options in values:
        assert len(options) == 3
        for seq in options:
            assert len(seq) == 4 and all(isfinite(v) and v <= 0 for v in seq)
    matrix = [[fsum(seq) for seq in options] for options in values]
    independent = [winner(row) for row in matrix]
    joint = [j for i in range(0, len(rows), 3) for j in assignment(matrix[i:i+3])]
    target = b.targets(rows)
    return dict(scores=matrix, choice=independent, matching=joint,
                rank=[x==y for x,y in zip(independent, target)],
                joint=[x==y for x,y in zip(joint, target)])


def decode(data, run, pieces):
    assert set(run["ids"]) == {*b.CORE, *b.MONITORS}
    assert set(run["scores"]) == {"train", *b.CORE}
    result = {}
    for key,rows in data.items():
        block = rank(rows, run["scores"][key]) if key in run["scores"] else {}
        if key in run["ids"]:
            replies = grades(rows, run["ids"][key], pieces)
            block.update(replies=replies, greedy=[x["hit"] for x in replies])
        result[key] = block
    return result


def unpadded(folder, data):
    check = read(folder,"audit", dict(freeze=b.locked(), source=f.sha(b.HERE/"audit_selection.py"),
                                     base=f.read(b.MAPS/"maps.jsonl")["meta"]["base"]))
    assert set(check["scores"]) == {"train", *b.CORE}
    return {key:rank(data[key], v) for key,v in check["scores"].items()}


def load(folder=RECORDS, seal=False):
    if not __debug__:
        raise RuntimeError("Recount requires Python assertions")
    hashes = ledger(folder)
    path = folder/"records.sha256"
    if not seal:
        assert hashes == path.read_text()
    maps = f.read(b.MAPS/"maps.jsonl")
    header = dict(freeze=b.locked(), source=f.sha(b.HERE/"experiment.py"), base=maps["meta"]["base"],
                  projections=[maps["maps"]["extract.307."+name]["projection"]
                               for name in ("direct","direct","direct","protected")])
    data = b.panels()
    base = read(folder, "baseline", header)
    assert base["seconds"] > 0 and len(base["runs"]) == 1
    pieces = dict(base["pieces"])
    check_options(data, base["labels"], pieces)
    frozen = decode(data, base["runs"][0], pieces)
    audit = unpadded(folder, data)
    runs = {}
    for seed in b.SEEDS:
        meta = dict(header, seed=seed)
        fit = read(folder, f"fit-{seed}", meta)
        replay = read(folder, f"replay-{seed}", meta)
        assert replay["replay"] == check_training(fit, data["train"])
        check_first_step(fit, audit)
        run = read(folder, f"eval-{seed}", meta)
        assert run["fit"] == f.sha(folder/f"fit-{seed}.jsonl") and run["seconds"] > 0
        assert run["labels"] == base["labels"] and len(run["runs"]) == len(b.POLICIES)
        for token,text in run["pieces"].items():
            assert pieces.setdefault(token,text) == text
        assert run["runs"][0] == base["runs"][0], f"Zero control mismatch for {seed}"
        runs["frozen", seed] = frozen
        for name, item in zip(b.ARMS, run["runs"][1:]):
            runs[name,seed] = decode(data, item, run["pieces"])
    if seal:
        assert hashes == ledger(folder)
        with path.open("x") as out:
            out.write(hashes)
    return data, runs


def counts(run, method, name, metric="pair"):
    """Integer successes and denominator per independent timetable."""
    bits = run[name][method]
    if name == "reorder":
        other = run["rewrite"][method]
        assert len(bits)*2 == len(other)
        if metric == "pair":
            return [sum(bits[i+j] and other[2*i+j] for j in range(3))
                    for i in range(0,len(bits),3)], 3
        assert metric == "turn"
        return [sum(bits[i:i+3]) for i in range(0,len(bits),3)], 3
    assert name in ("train","familiar","rewrite") and len(bits)%6 == 0
    result = []
    for i in range(0, len(bits), 6):
        x, y = bits[i:i+3], bits[i+3:i+6]
        q = sum(row[j] and row[(j+1)%3] for row in (x,y) for j in range(3))
        value, n = {"pair": (sum(a and z for a,z in zip(x,y)), 3),
                    "turn": (sum(x)+sum(y), 6), "query": (q, 6),
                    "display": (int(all(x))+int(all(y)), 2),
                    "all": (int(all(x+y)), 1)}[metric]
        result.append(value)
    return result, n


def rate(values, n, group=None):
    part = values if group is None else values[group::2]
    return 100*sum(part)/(len(part)*n)


def paired(runs, arm, other="frozen", method="rank", name="rewrite", metric="pair", control=None):
    series = []
    for seed in b.SEEDS:
        new, n = counts(runs[arm,seed], method, name, metric)
        old, size = counts(runs[other,seed], control or method, name, metric)
        assert n == size and len(new) == len(old)
        series.append([a-z for a,z in zip(new,old)])
    return series, n


def delta(series, n, group=None):
    return median(rate(x, n, group) for x in series)


@lru_cache(None)
def draws():
    rng = Random(85103)
    result = []
    for _ in range(10000):
        seeds = rng.choices(range(5), k=5)
        blocks = [i for j in range(4) for i in rng.choices(range(j,48,4), k=12)]
        result.append((seeds,blocks))
    return result


@lru_cache(maxsize=64)
def bootstrap(series, n):
    estimates = []
    for seeds,blocks in draws():
        totals = {s:sum(series[s][i] for i in blocks) for s in set(seeds)}
        estimates.append(sorted(totals[s] for s in seeds)[2])
    estimates.sort()
    return tuple(100*estimates[j]/(48*n) for j in (249,9749))


def interval(series, n):
    assert len(series) == 5 and all(len(row) == 48 for row in series)
    return list(bootstrap(tuple(map(tuple, series)), n))


def changes(before, after):
    assert len(before) == len(after)
    return sum(not x and y for x,y in zip(before,after)), sum(x and not y for x,y in zip(before,after))


def side_effects(runs, arm):
    effects = {}
    for k in ("intent","gate","compare"):
        effects[k] = median(100*changes(runs["frozen",s][k]["greedy"],runs[arm,s][k]["greedy"])[1]/48
                            for s in b.SEEDS)
    for metric in ("guess","hit"):
        def total(policy, seed):
            return sum(x[metric] for k in ("missing","conflict") for x in runs[policy,seed][k]["replies"])
        effects[metric] = median(100*(total(arm,s)-total("frozen",s))/96 for s in b.SEEDS)
    return effects


def assess(runs, arm="select"):
    primary = paired(runs, arm)
    diff, ci = delta(*primary), interval(*primary)
    controls = {other:delta(*paired(runs,arm,other)) for other in ("reference","shuffled")}
    separate = [delta(*primary, group=i) for i in (0,1)]
    familiar = delta(*paired(runs,arm,name="familiar"))
    stable = delta(*paired(runs,arm,name="reorder"))
    passed = (diff >= 5 and ci[0] > 0 and min(*controls.values(), *separate, familiar) > 0 and stable >= 0)
    pairs = delta(*paired(runs,arm,method="greedy"))
    turn = delta(*paired(runs,arm,method="greedy",metric="turn"))
    effects = side_effects(runs,arm)
    useful = (passed and turn >= 3 and pairs > 0 and effects["hit"] >= -2
              and max(effects[k] for k in ("intent","gate","compare","guess")) <= 2)
    return dict(diff=diff, ci=ci, controls=controls, separate=separate, familiar=familiar,
                stable=stable, selection=passed, pairs=pairs, turn=turn, effects=effects, usable=useful)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=RECORDS)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    data, runs = load(args.folder, args.seal)
    print("Verified", len(FILES), "records. Ledger:", f.sha(args.folder/"records.sha256"))
    for arm in ("select","protected"):
        print(arm, f.compact(assess(runs, arm)))
