"""Resolve the observed downstream response to omitting attention 14."""
import argparse
from itertools import permutations
from math import fsum
from pathlib import Path

import pathstudy as p
from residual import bits, f, normalized


def score(v, w, units):
    """Reconstruct the Q8_K activation and dot against the dequantized weight."""
    assert len(v) == len(w) == 1024 and len(units) == 4
    result = 0.0
    for i, unit in enumerate(units):
        lo = 256 * i
        group = v[lo:lo + 256]
        peak = max(group, key=abs)
        if not peak or not unit:
            continue
        factor = f(-127 / peak)
        integers = [round(x / unit) for x in w[lo:lo + 256]]
        assert all(a * unit == b for a, b in zip(integers, w[lo:lo + 256]))
        dot = sum(a * round(f(b * factor)) for a, b in zip(integers, group))
        result = f(result + f(f(dot) * f(unit * f(1 / factor))))
    return result


def effects(rows):
    assert len(rows) == 8
    values = [r["margin"] for r in rows]
    totals = [0.0] * 3
    for order in permutations(range(3)):
        mask = 0
        for i in order:
            new = mask | (1 << i)
            totals[i] += values[new] - values[mask]
            mask = new
    result = []
    for i, name in enumerate(("ffn14", "conv15", "ffn15")):
        changed = sum(rows[m]["winner"] != rows[m | (1 << i)]["winner"] for m in range(8) if not (m >> i) & 1)
        result.append(dict(site=name, mean=totals[i] / 6, flips=changed))
    assert abs(fsum(r["mean"] for r in result) - (values[-1] - values[0])) < 1e-12
    return result


def design(out, lab=None):
    root = out.parent
    p.check(root, lab)
    prior = root / "residual"
    assert all(p.sha(prior / k) == h for k, h in p.read(prior / "observations.json").items())
    sources = ("late.py", "late.mk", "late.c", "LATE.md", "residual.py", "residual.c")
    return dict(main=p.sha(root / "freeze.json"), source={n: p.sha(p.HERE / n) for n in sources},
                observations=p.sha(prior / "observations.json"), results=p.sha(prior / "results.json"),
                projection=p.sha(root / "binding/projection.json"))


def check(out, lab=None):
    meta = p.read(out / "freeze.json")
    assert meta["design"] == design(out, lab)
    if lab:
        assert meta["binary"] == p.sha(lab / "bin/late")


def hashes(out):
    return {n: p.sha(out / n) for n in ("freeze.json", "trace.f32", "logits.f32")}


def row_summary(row, intact, units, eps, trace, logits, old):
    a, b = row["a"], row["b"]
    wa, wb = intact[-2:]
    delta = [x - y for x, y in zip(wa, wb)]
    learn = intact[97]
    before = intact[60]  # vector 33+27: the residual immediately before attention 14
    changed = []
    for m in range(8):
        data = [p.f32row(trace, 1024)[1] for _ in range(10)]
        previous = before
        for j in range(4):
            predicted, gain = normalized(previous, intact[94 + j], eps)
            assert bits(predicted) == bits(data[6 + j])
            if j < 3:
                if not (m >> j) & 1:
                    assert bits(data[j]) == bits(intact[30 + j])
                assert bits([x + y for x, y in zip(previous, data[j])]) == bits(data[3 + j])
                previous = data[3 + j]
        raw, v = p.f32row(logits, 65536)
        if m == 7:
            assert raw == old.read(len(raw))
        assert v[a] == score(data[-1], wa, units[a]) and v[b] == score(data[-1], wb, units[b])
        margin = v[a] - v[b]
        dense = fsum(x * y for x, y in zip(data[-1], delta))
        unscaled = fsum(x * w * d for x, w, d in zip(previous, learn, delta))
        changed.append(dict(winner=v.index(max(v)), a=v[a], b=v[b], margin=margin, gain=gain,
                            unscaled=unscaled, dense=dense, projection=margin - dense))
    held = changed[0]
    # Compare identical final scale and identical later addends first. Then
    # change gain, normalization rounding and final quantized readout in turn.
    difference = [x - y + z for x, y, z in zip(
        # Recapture the held final sum via the exact ordered additions.
        [f(f(f(u + a) + b) + c) for u, a, b, c in zip(before, *intact[30:33])],
        intact[64], intact[29])]
    terms = dict(add=fsum(x * w * d * row["gain"] for x, w, d in zip(difference, learn, delta)),
                 gain=(held["gain"] - row["gain"]) * held["unscaled"],
                 norm=held["dense"] - held["gain"] * held["unscaled"] - row["norm_rounding"],
                 head=held["projection"] - row["projection_change"])
    direct = row["margin"] - row["terms"][29]
    assert abs(direct + fsum(terms.values()) - held["margin"]) <= 1e-9
    return dict(index=row["index"], direct=direct, corrections=terms, masks=changed, effects=effects(changed))


def readout(out):
    check(out)
    assert hashes(out) == p.read(out / "observations.json")
    root = out.parent
    prior = root / "residual"
    eps = p.read(root / "freeze.json")["directory"]["properties"]["lfm2.attention.layer_norm_rms_epsilon"]
    projection = p.read(root / "binding/projection.json")
    result = []
    with (out / "trace.f32").open("rb") as trace, (out / "logits.f32").open("rb") as logits, \
            (prior / "trace.f32").open("rb") as earlier, (prior / "logits.f32").open("rb") as old:
        for j, r in enumerate(p.read(prior / "results.json")["rows"]):
            intact = [p.f32row(earlier, 1024)[1] for _ in range(133)]
            proj = projection[r["index"]]
            units = {token: [s[1] for s in parts] for token, *parts in proj["terms"]}
            assert score(intact[130], intact[131], units[r["a"]]) == proj["a"]
            assert score(intact[130], intact[132], units[r["b"]]) == proj["b"]
            old.seek((j * 33 + 29) * 262144)
            result.append(row_summary(r, intact, units, eps, trace, logits, old))
        assert len(result) == 18 and not trace.read(1) and not logits.read(1) and not earlier.read(1)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "replay"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--lab", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    lab = args.lab.resolve() if args.lab else None
    if args.mode == "freeze":
        stamp = design(out, lab)
        out.mkdir(mode=0o700)
        p.save(out / "freeze.json", dict(utc=p.now(), design=stamp, binary=p.sha(lab / "bin/late")))
        print("Frozen", p.sha(out / "freeze.json"))
    else:
        if args.mode == "collect":
            check(out, lab)
            src = out.parent / "residual"
            count = p.execute([lab / "bin/late", lab / p.GEN, src / "trace.f32", src / "logits.f32",
                               out / "trace.f32", out / "logits.f32"], (src / "positions.txt").read_bytes())
            assert count == b"18\n"
            check(out, lab)
            p.save(out / "observations.json", hashes(out))
            p.save(out / "results.json", readout(out))
        assert p.read(out / "results.json") == readout(out)
        print("PASS: late computation, 18 tables of eight", p.sha(out / "results.json"))
