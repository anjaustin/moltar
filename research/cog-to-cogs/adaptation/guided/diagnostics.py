"""Reconstruct every fixed map without the checkpoint and audit localization."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import describe, directions, locate, positions, unit
from runtime import cases, p, t


def ranking(blocks, matrix):
    """Diagnostic only: how much gradient energy lies in each whole block pair?"""
    energy = matrix.square().sum(0)
    return sorted(((float(energy[positions(blocks, pair)].sum() / energy.sum()), pair)
                   for pair in combinations(blocks, 2)), reverse=True)


def stability(blocks, data, labels):
    """Leave each whole profiling pair out and recompute the two-block choice."""
    pairs = Counter()
    for j in range(0, len(labels), 2):
        # Keep equal weight per family even when one loses two observations.
        left = t.arange(len(labels) // 2)
        half = len(left)
        a, b = left, left + half
        keep = [group[(group != j) & (group != j+1)] for group in (a, b)]
        score = t.zeros(len(blocks), dtype=t.float64)
        for name in ("a", "g"):
            matrix = unit(data[name].reshape(len(labels), len(blocks), 32))
            for idx in keep:
                good, bad = idx[labels[idx]], idx[~labels[idx]]
                if len(good) and len(bad):
                    diff = matrix[good].mean(0) - matrix[bad].mean(0)
                    score += diff.square().sum(1)
        chosen = sorted(range(6), key=lambda i: (-float(score[i]), i))[:2]
        pairs[tuple(sorted(blocks[i] for i in chosen))] += 1
    return pairs


def analyze(folder):
    t.set_num_threads(4)
    profile = p.read(folder / "profile.jsonl")
    probes = p.read(folder / "probes.jsonl")
    assert probes["profile"] == p.file_hash(folder / "profile.jsonl")
    data = {k: t.tensor(probes[k], dtype=t.float32).double() for k in ("a", "g", "diagnostic")}
    labels = t.tensor([row["grade"] == "correct" for row in profile["greedy"]])
    blocks = profile["blocks"]
    selected, scores = locate(blocks, data, labels)
    assert selected == profile["selected"] and scores == profile["scores"]
    maps, spectra = directions(blocks, selected, data, labels)
    assert spectra == profile["spectra"]
    records = describe(maps, data["diagnostic"])
    assert records == profile["maps"]
    edits = p.read(folder / "intervention.jsonl")
    assert edits["probes"] == p.file_hash(folder / "probes.jsonl")
    average = data["g"].mean(0)
    for name, (q, _) in maps.items():
        key = records[name]["projection"]
        assert edits["keys"][name] == key and edits["norm"] == .05
        q = q.double()
        step = .05 * q @ unit(q.T @ average)
        predicted = data["diagnostic"] @ step.float().double()
        assert predicted.tolist() == edits["shifts"][key]["linear"]
    print("Reconstructed all 40 projection digests, spectra, capture and predicted changes.")
    for arm in cases.ARMS:
        block = [records[f"{arm}.{seed}"] for seed in cases.SEEDS]
        mean = t.tensor([r["capture"] for r in block]).mean(0)
        print(arm, "mean fraction of squared optimization gradients", *[round(float(x), 5) for x in mean])
    print("Block selection under pair deletion:", stability(blocks, data, labels))
    centroids = []
    for key in ("g", "diagnostic"):
        matrix = data[key]
        pairs = ranking(blocks, matrix)
        ix = next(i for i, (_, pair) in enumerate(pairs) if list(pair) == selected)
        shares = matrix.reshape(len(matrix), len(blocks), 32).square().sum((0, 2)) / matrix.square().sum()
        print(key, "energy per block", [round(x, 5) for x in shares.tolist()])
        print(key, "selected pair", ix+1, "of", len(pairs), "energy", round(pairs[ix][0], 5))
        means = t.stack([m.mean(0) for m in matrix[:, positions(blocks, selected)].chunk(2)])
        centroids.append(unit(means))
        print(key, "family mean gradient norms on selected sites", means.norm(dim=1).tolist(),
              "cosine", float(unit(means)[0] @ unit(means)[1]))
    print("Profile vs optimization gradient cosine by family",
          (centroids[0]*centroids[1]).sum(1).tolist())


if __name__ == "__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv) > 1 else cases.HERE / "records")
