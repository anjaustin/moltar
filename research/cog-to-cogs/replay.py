"""Measure conditional scores and activation differences after free generation."""
import argparse
from array import array
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from study import GEN, HERE, check_models, fixtures, sha, validate


VERBS = ("has", "contains")


def inputs(folder, neighbors=False):
    for i, case in enumerate(fixtures(neighbors)):
        arms = validate(case, json.loads((folder / str(i) / "0.json").read_text()))
        for note in (1, 0):
            yield (i, note), case, arms[note]


def line(case, row, neighbors):
    family = case["family"]
    fields = [family["subject"], *family["values"]]
    if neighbors:
        fields.append(case["other"])
    fields.extend([len(row["prompt"]), *row["prompt"]])
    return " ".join(map(str, fields))


def collect(args, verb=None):
    out = args.out / verb if verb else args.out
    out.mkdir(mode=0o700, parents=True)
    meta = json.loads((args.host / "metadata.json").read_text())
    assert meta["models"] == check_models(args.data)
    rows = [line(case, row, verb) + "\n" for _, case, row in inputs(args.host, bool(verb))]
    payload = "".join(rows).encode()
    (out / "prompts.txt").write_bytes(payload)
    with (out / "shapes.jsonl").open("xb") as stream:
        cmd = [args.bin / "cog-probe", args.data / GEN, out / "logits.f32", out / "layers.f32"]
        result = subprocess.run(cmd + ([verb] if verb else []), input=payload, stdout=stream,
                                stderr=subprocess.PIPE)
        if result.returncode:
            raise RuntimeError(result.stderr[-1200:])
    info = {"binary": sha(args.bin / "cog-probe"), "source": sha(HERE / "probe.c"),
            "byteorder": sys.byteorder, "prompts": len(rows), "verb": verb}
    (out / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")


def floats(src, n, byteorder):
    data = array("f")
    data.fromfile(src, n)
    if byteorder != sys.byteorder:
        data.byteswap()
    assert all(map(math.isfinite, data))
    return data


def distance(a, b):
    """One minus cosine for two nonzero measured vectors."""
    dot = math.sumprod if hasattr(math, "sumprod") else lambda x, y: math.fsum(i*j for i, j in zip(x, y))
    assert len(a) == len(b)
    return 1 - dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


def compare(cases, vectors, note, rows):
    results = {}
    for varied, held in (("other", "total"), ("total", "other")):
        pairs = []
        by_layer = []
        for (i, x), (j, y) in itertools.combinations(enumerate(cases), 2):
            if x["family"] != y["family"] or x[held] != y[held]:
                continue
            a, b = rows[i, note], rows[j, note]
            if (a["passages"] != b["passages"] or len(a["prompt"]) != len(b["prompt"])
                    or sum(u != v for u, v in zip(a["prompt"], b["prompt"])) != 1):
                continue
            pairs.append([i, j])
            deltas = [distance(u, v) for u, v in zip(vectors[i, note], vectors[j, note])]
            by_layer.append(deltas)
        results[varied] = dict(pairs=pairs, means=[statistics.mean(col) for col in zip(*by_layer)])
    return results


def analyse(host, out, verb=None):
    info = json.loads((out / "metadata.json").read_text())
    assert info.get("verb") == verb
    shapes = [json.loads(s) for s in (out / "shapes.jsonl").read_text().splitlines()]
    prompts = (out / "prompts.txt").read_text().splitlines()
    cases = fixtures(bool(verb))
    assert len(shapes) == len(prompts) == info["prompts"] == 2 * len(cases)
    results, vectors, rows = [], {}, {}
    with (out / "logits.f32").open("rb") as scores, (out / "layers.f32").open("rb") as activations:
        for j, (key, case, row) in enumerate(inputs(host, bool(verb))):
            i, note = key
            rows[key] = row
            s = shapes[j]
            assert (s["width"], s["layers"], s["vocab"]) == (1024, 16, 65536)
            opts = s["options"][:4]
            assert len(set(s["options"])) == len(s["options"]) == 4 + bool(verb)
            assert all(0 <= t < s["vocab"] for t in s["options"])
            values = case["family"]["values"]
            assert prompts[j] == line(case, row, verb)
            logits = floats(scores, s["vocab"], info["byteorder"])
            vectors[key] = [floats(activations, s["width"], info["byteorder"])
                            for _ in range(s["layers"] + 1)]
            k = len(s["prefix"])
            same = row["ids"][:k] == s["prefix"] and k < len(row["ids"])
            if same:
                # Compare the actual free-generation fork with the replay.
                for token, score, _ in row["top"][k]:
                    assert logits[token] == array("f", [score])[0]
                assert logits[row["ids"][k]] == max(logits)
            high = max(logits)
            norm = high + math.log(math.fsum(math.exp(v - high) for v in logits))
            logp = [logits[token] - norm for token in opts]
            winners = [v for v, p in zip(values, logp) if p == max(logp)]
            correct = opts[values.index(case["total"])]
            unrelated = s["options"][4] if verb else opts[values.index(case["other"])]
            results.append(dict(i=i, note=note, same_prefix=same, logp=logp, winners=winners,
                                rank=1 + sum(v > logits[correct] for v in logits),
                                difference=logits[correct] - logits[unrelated]))
        assert not scores.read(1) and not activations.read(1)
    if verb:
        return results
    return dict(scores=results, layers={str(a): compare(cases, vectors, a, rows) for a in (0, 1)})


def prefixes(host, out):
    scores = {verb: analyse(host, out / verb, verb) for verb in VERBS}
    shapes = [[json.loads(s) for s in (out / v / "shapes.jsonl").read_text().splitlines()]
              for v in VERBS]
    changed = set()
    for a, b in zip(*shapes):
        assert a["options"] == b["options"] and len(a["prefix"]) == len(b["prefix"])
        diff = [(x, y) for x, y in zip(a["prefix"], b["prefix"]) if x != y]
        assert len(diff) == 1
        changed.update(diff)
    assert len(changed) == 1
    return scores


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--neighbors", action="store_true")
    args = parser.parse_args()
    if args.bin and args.data:
        for verb in VERBS if args.neighbors else (None,):
            collect(args, verb)
    elif args.bin or args.data:
        parser.error("Supply both --bin and --data for collection, or neither for offline verification")
    output = prefixes(args.host, args.out) if args.neighbors else analyse(args.host, args.out)
    print(json.dumps(output, indent=2))
