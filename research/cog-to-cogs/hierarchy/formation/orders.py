"""Post-run comparison of all permutations of the four timing objectives."""
from collections import Counter, defaultdict
from itertools import permutations
from math import fsum, log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen import HERE, check, digest, load, save
from partition import METRICS, by_row, freeze, leaf, learn, probabilities

RESULT = "056c580ffb9114ff26b9b7aee0d73cc9aab7efaaf6a4426350a00db224b00cd7"
PLAN = "ac136ca65238a1949f8288288e5b5fa3bf9d3af7e6326ee379f71f91f7850e27"


def original(folder):
    assert digest(HERE/"results.json") == RESULT and digest(HERE/"DIAGNOSTICS.md") == PLAN
    run = load(HERE/"results.json")
    assert check(folder) == run["inputs"] and digest(HERE/"partition.py") == run["reader"]
    return run


def permutations_of_stages(folder, run):
    rows = by_row(folder/"cases.bin", run["inputs"]["rows"])
    words, groups, past = Counter(), defaultdict(lambda: [0]*5), []
    orders = {"".join(p): tuple(map(int, p)) for p in permutations("1234")}
    scores = {key: [] for key in orders}
    for block in run["blocks"]:
        assert len(past) == block["earlier_cases"]
        new = [case for _ in range(block["after"], block["through"]) for case in next(rows)]
        assert len(new) == block["scored"]
        for key, order in orders.items():
            tree = learn(groups, order)
            tables, desc = freeze(tree, past)
            losses = {m: [] for m in METRICS}
            for x, y, band, v in new:
                stats = tables[leaf(tree, x)] if past else ([0]*5, {}, 0, 0)
                q = probabilities(stats, y, band, words[y]+1, len(past)+v)
                for m, (a, b) in zip(METRICS, q, strict=True):
                    assert 0 < a <= b
                    losses[m].append(-log2(a/b))
            bits = {m: fsum(vals) for m, vals in losses.items()}
            if key in ("1234", "4321"):
                name = "broad" if key == "1234" else "local"
                assert desc["readout"] == block["partition"][name]["readout"]
                assert bits == block["bits"][name]
            scores[key].append(bits)
        for x, y, band, _ in new:
            words[y] += 1
            groups[x][band] += 1
            past.append((x, y, band))
    assert len(past) == run["cases"] and next(rows, None) is None
    return {key: {m: fsum(b[m] for b in blocks) for m in METRICS} for key, blocks in scores.items()}


def swaps(scores):
    comparisons = {}
    for i in range(3):
        totals = {m: [] for m in METRICS}
        for key, bits in scores.items():
            if key[i] < key[i+1]:
                reverse = key[:i]+key[i+1]+key[i]+key[i+2:]
                for m in METRICS:
                    totals[m].append(scores[reverse][m]-bits[m])
        comparisons[i+1] = {}
        for m, changes in totals.items():
            assert len(changes) == 12
            comparisons[i+1][m] = dict(better=sum(x > 0 for x in changes), tied=changes.count(0),
                                        worse=sum(x < 0 for x in changes), bits_saved=fsum(changes))
    return comparisons


def main(folder, out):
    run = original(folder)
    scores = permutations_of_stages(folder, run)
    assert scores["1234"] == run["bits"]["broad"] and scores["4321"] == run["bits"]["local"]
    means = {first: {m: fsum(s[m] for k, s in scores.items() if k[0] == first)/6
                     for m in METRICS} for first in "1234"}
    pairs = swaps(scores)
    save(out, dict(reader=digest(Path(__file__)), original=RESULT, plan=PLAN, cases=run["cases"],
                   bits=scores, mean_by_first=means, broader_earlier=pairs))
    print(means, pairs, digest(out))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB orders.py OUTPUT_DIR NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
