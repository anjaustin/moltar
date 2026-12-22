"""Reconstruct and perturb the residual stream at the last prefix position."""
import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import struct

import pathstudy as p


def f(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits(vec):
    return struct.pack("<1024f", *vec)


def normalized(x, weights, epsilon):
    assert len(x) == len(weights) == 1024
    square = 0.0
    for v in x:
        square += f(v * v)
    scale = f(1 / f(math.sqrt(f(f(square / 1024) + epsilon))))
    return [f(f(v * scale) * w) for v, w in zip(x, weights)], scale


def budget(vectors, epsilon, projection, observed):
    """Accounting identity at the final RMS scale. Direct effects are additive."""
    assert len(vectors) == 133
    x, branches, sums = vectors[0], vectors[1:33], vectors[33:65]
    scales, norms = vectors[65:98], vectors[98:131]
    a, b = vectors[-2:]
    for i in range(33):
        state = sums[i - 1] if i else x
        norm, gain = normalized(state, scales[i], epsilon)
        assert bits(norm) == bits(norms[i]), ("norm", i)
        if i < 32:
            assert bits([v + w for v, w in zip(state, branches[i])]) == bits(sums[i]), ("add", i)
    # The dense projection uses both GGUF rows before quantizing the activation.
    delta = [v - w for v, w in zip(a, b)]
    direction = [gain * w * diff for w, diff in zip(scales[-1], delta)]

    def dot(state, weights):
        return math.fsum(v * w for v, w in zip(state, weights))

    components = [dot(v, direction) for v in [x] + branches]
    pre_norm = dot(sums[-1], direction)
    dense = dot(norms[-1], delta)
    assert abs(dense - (projection["dense_a"] - projection["dense_b"])) <= 1e-9
    assert abs(dot(norms[-1], a) - projection["dense_a"]) <= 1e-9
    assert abs(dot(norms[-1], b) - projection["dense_b"]) <= 1e-9
    # Compute loss from each add and from norm separately, without defining either
    # to be whatever residual would force agreement with the measured logit.
    errors = []
    for prior, branch, actual in zip([x] + sums[:-1], branches, sums):
        errors.append(dot([u - (v + w) for u, v, w in zip(actual, prior, branch)], direction))
    add_rounding = math.fsum(errors)
    norm_rounding = dot([u - v * gain * w for u, v, w in zip(norms[-1], sums[-1], scales[-1])], delta)
    assert abs(math.fsum(components + errors) - pre_norm) <= 1e-9
    assert abs(math.fsum(components + errors + [norm_rounding]) - dense) <= 1e-9
    head = observed - dense
    assert abs(math.fsum(components + errors + [norm_rounding, head]) - observed) <= 1e-9
    return dict(gain=gain, terms=components, add_rounding=add_rounding, norm_rounding=norm_rounding,
                dense=dense, projection_change=head)


def design(out, lab=None):
    root = out.parent
    p.check(root, lab)
    study = root / "binding"
    meta = p.read(study / "freeze.json")
    inputs = (study / "input.txt").read_bytes().splitlines()
    observations = p.read(study / "observations.json")
    assert all(p.sha(study / n) == h for n, h in observations.items())
    assert len(inputs) == len(meta["order"]) == 225
    rows, lines = [], []
    for index, ((case, tag), line) in enumerate(zip(meta["order"], inputs)):
        record = meta["inputs"][case]
        bits = record["bits"]
        if not bits or any(bits[2:]) or sum(bits[:2]) > 1:
            continue
        n, k, *ids = map(int, line.split())
        family = record["family"]
        a, b = p.OPTIONS[family]
        assert ids[n:] == meta["prefixes"][tag] and len(ids) == n + k
        rows.append(dict(index=index, case=case, prefix=tag, family=family, condition=bits[0],
                         exchange=bits[1], a=a, b=b))
        lines.append(" ".join(map(str, [n, k, a, b] + ids)))
    assert len(rows) == 18 and len({r["case"] for r in rows}) == 6
    payload = ("\n".join(lines) + "\n").encode()
    files = ("RESIDUAL.md", "residual.c", "residual.py", "residual.mk")
    return dict(rows=rows, main=p.sha(root / "freeze.json"), observations=p.sha(study / "observations.json"),
                source={n: p.sha(p.HERE / n) for n in files}, payload=sha256(payload).hexdigest()), payload


def check(out, lab=None):
    stamp = p.read(out / "freeze.json")
    meta, payload = design(out, lab)
    assert meta == stamp["design"] and payload == (out / "positions.txt").read_bytes()
    if lab:
        assert p.sha(lab / "bin/residual") == stamp["binary"]
    return meta


def hashes(out):
    return {n: p.sha(out / n) for n in ("freeze.json", "positions.txt", "trace.f32", "logits.f32")}


def readout(out):
    meta = check(out)
    assert hashes(out) == p.read(out / "observations.json")
    study = out.parent / "binding"
    prior = p.read(study / "projection.json")
    eps = p.read(out.parent / "freeze.json")["directory"]["properties"]["lfm2.attention.layer_norm_rms_epsilon"]
    rows = []
    with (out / "trace.f32").open("rb") as f, (out / "logits.f32").open("rb") as g, \
            (study / "layers.f32").open("rb") as layers, (study / "logits.f32").open("rb") as logits:
        for info in meta["rows"]:
            i, a, b = info["index"], info["a"], info["b"]
            vectors = [p.f32row(f, 1024)[1] for _ in range(133)]
            layers.seek(i * 17 * 4096)
            assert b"".join(bits(x) for x in vectors[98:131:2]) == layers.read(17 * 4096)
            raw, v = p.f32row(g, 65536)
            logits.seek(i * len(raw))
            assert logits.read(len(raw)) == raw
            margin = v[a] - v[b]
            winner = v.index(max(v))
            assert (v[a], v[b], winner) == (prior[i]["a"], prior[i]["b"], prior[i]["best"])
            accounting = budget(vectors, eps, prior[i], margin)
            omitted = []
            for j in range(32):
                _, w = p.f32row(g, 65536)
                other = w.index(max(w))
                omitted.append(dict(layer=j // 2, branch="ffn" if j % 2 else
                                    "attention" if j // 2 in p.LAYERS else "conv",
                                    winner=other, a=w[a], b=w[b], change=w[a] - w[b] - margin))
            rows.append(dict(**info, winner=winner, margin=margin, **accounting, omit=omitted))
        assert not f.read(1) and not g.read(1)
    counts = Counter()
    for row in rows:
        for trial in row["omit"]:
            if trial["winner"] != row["winner"]:
                counts[trial["branch"]] += 1
    return dict(rows=rows, changes=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "replay"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--lab", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    lab = args.lab.resolve() if args.lab else None
    if args.mode == "freeze":
        meta, payload = design(out, lab)
        out.mkdir(mode=0o700)
        (out / "positions.txt").write_bytes(payload)
        p.save(out / "freeze.json", dict(utc=p.now(), design=meta, binary=p.sha(lab / "bin/residual")))
        print("Frozen", p.sha(out / "freeze.json"))
        return
    if args.mode == "collect":
        check(out, lab)
        result = p.execute([lab / "bin/residual", lab / p.GEN, out / "trace.f32", out / "logits.f32"],
                           (out / "positions.txt").read_bytes())
        assert result == b"18\n"
        check(out, lab)
        p.save(out / "observations.json", hashes(out))
        p.save(out / "results.json", readout(out))
    assert p.read(out / "results.json") == readout(out)
    print("PASS: 18 residual decompositions, 576 omissions", p.sha(out / "results.json"))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
