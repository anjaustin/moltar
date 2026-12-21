"""Fit the experimental evidence scorer. Python 3.9+, NumPy, no model gradients."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from fixtures import cases
from reserve import PAIRS


def dataset():
    rows = cases()
    for i, (q, yes, no) in enumerate(PAIRS):
        for label, doc in [(1, yes), (0, no)]:
            rows.append(dict(split="reserve", family="manual", edit=i, question=q,
                             document=doc, supported=label))
    labels = {}
    for r in rows:
        pair = (r["question"], r["document"])
        assert labels.setdefault(pair, r["supported"]) == r["supported"]
    for key in ("question", "document"):
        reserved = {r[key] for r in rows if r["split"] == "reserve"}
        assert reserved.isdisjoint(r[key] for r in rows if r["split"] != "reserve")
    return rows


def extract(rows, args):
    if hashlib.sha256(args.model.read_bytes()).hexdigest() != (
            "82e64c8fbd047a5ac7187be5f7d11bddc122c190a7bfcbd8bbfece42bc8fa5e7"):
        raise ValueError("Expected the pinned ColBERT Q4_0 model")
    text = "".join(f"{r['question']}\t{r['document']}\n" for r in rows)
    result = subprocess.run([args.pairs, args.model], input=text, text=True,
                            env=dict(os.environ, LLAMA_ARG_N_GPU_LAYERS="0"),
                            stdout=subprocess.PIPE, check=True)
    identity, values = result.stdout.split("\n", 1)
    if identity != "a39bcd6e1a98e506":
        raise ValueError("Extractor did not report the pinned ColBERT fingerprint")
    data = np.loadtxt(io.StringIO(values))
    if data.shape != (len(rows), 19) or not np.isfinite(data).all():
        raise ValueError("Incomplete or malformed feature table")
    return identity, data


def logistic(x, y):
    """Regularized logistic regression, unpenalized intercept."""
    x = np.column_stack([x, np.ones(len(y))])
    penalty = np.eye(x.shape[1]) * (0.002 * len(y))
    penalty[-1, -1] = 0
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -40, 40)))
        hessian = (x.T * (p * (1-p))) @ x + penalty
        delta = np.linalg.solve(hessian, x.T @ (p-y) + penalty @ w)
        w -= delta
        if np.linalg.norm(delta) < 1e-9:
            return w[:-1], w[-1]
    raise RuntimeError("Fit did not converge")


def contrast_basis(x, edits):
    # Each supported example is followed by its unsupported counterpart.
    # Downweight changes which leave support intact (value, order, distractor).
    direct = x[::2]
    noise = np.vstack([direct[edits == i] - direct[edits == 1] for i in (2, 3, 5)])
    cov = noise.T @ noise / len(noise) + np.eye(x.shape[1])
    whitening = np.linalg.inv(np.linalg.cholesky(cov)).T
    delta = (direct - x[1::2]) @ whitening
    _, _, vt = np.linalg.svd(delta, full_matrices=False)
    return whitening @ vt.T


def metrics(margin, y):
    ok = (margin >= 0) == y
    return dict(correct=int(ok.sum()), rows=len(ok),
                accepted_supported=int(ok[::2].sum()),
                accepted_missing=int((~ok[1::2]).sum()),
                both=int((ok[::2] & ok[1::2]).sum()), pairs=len(ok)//2)


def fit(rows, data):
    x = data[:, 1:]
    split = np.array([r["split"] for r in rows])
    train, dev, test = (split == s for s in ("train", "dev", "test"))
    y = np.array([r["supported"] for r in rows])
    assert np.all(y[::2] == 1) and np.all(y[1::2] == 0)
    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0).clip(min=1e-6)
    z = (x-mean) / scale
    edits = np.array([r["edit"] for r in rows])[train][::2]
    basis = contrast_basis(z[train], edits)

    def project(b):
        coeff, intercept = logistic(z[train] @ b, y[train])
        # Fuse standardization, the frozen projection and shared vector for C.
        weight = (b @ coeff) / scale
        bias = intercept - mean @ weight
        margin = x @ weight + bias
        np.testing.assert_allclose(margin, z @ b @ coeff + intercept, atol=1e-9)
        return dict(margin=margin, bias=bias, weight=weight, basis=b, coeff=coeff,
                    intercept=intercept)

    fits = {k: project(basis[:, :k]) for k in (1, 2, 4, 6, 8)}
    validation = {k: metrics(f["margin"][dev], y[dev]) for k, f in fits.items()}
    rank = max(validation, key=lambda k: (validation[k]["both"],
                                          -validation[k]["accepted_missing"], -k))
    chosen = fits[rank]
    # Defer to normal chat where the development classes overlap. Keep the
    # original signed margins so decisions remain inspectable in shadow mode.
    low = min(0., chosen["margin"][dev & (y == 1)].min())
    high = max(0., chosen["margin"][dev & (y == 0)].max())
    chosen["defer_min"] = int(np.floor(1000 * low))
    chosen["defer_max"] = int(np.floor(1000 * high))
    identity = np.eye(z.shape[1])
    raw = data[:, 0]
    raw = (raw - raw[train].mean()) / raw[train].std()
    slope, offset = logistic(raw[train, None], y[train])
    predictions = {
        "always": np.ones(len(rows)),
        "maxsim": raw*slope[0]+offset,
        "unit": x[:, 0] - .5,
        "rule": np.where((x[:, 0] == 1) & (x[:, 4] >= .75) & (x[:, 7] == 0)
                         & (x[:, 8] == 0), 1., -1.),
        "lexical_linear": project(identity[:, :10])["margin"],
        "full_linear": project(identity)["margin"],
        "projection": chosen["margin"],
    }
    report = dict(training_rows=int(train.sum()), rank=rank, validation=validation,
                  test={k: metrics(m[test], y[test]) for k, m in predictions.items()})
    reserved = split == "reserve"
    if reserved.any():
        report["reserve"] = {k: metrics(m[reserved], y[reserved]) for k, m in predictions.items()}
    for row, features, margins in zip(rows, data, zip(*predictions.values())):
        row["features_with_score"] = features.tolist()
        row["margins"] = dict(zip(predictions, margins))
    return chosen, report, dict(mean=mean, scale=scale)


def header(identity, model):
    weights = ",\n    ".join(f"{w:.15g}" for w in model["weight"])
    return f"""/* Generated by experiment/train.py. Fused projection and logistic head. */
#ifndef MOLTAR_EVIDENCE_WEIGHTS_H
#define MOLTAR_EVIDENCE_WEIGHTS_H

#include "moltar_evidence.h"

#define EVIDENCE_MODEL UINT64_C(0x{identity})
#define EVIDENCE_DEFER_MIN ({model["defer_min"]})
#define EVIDENCE_DEFER_MAX ({model["defer_max"]})
static const double evidence_bias = {model["bias"]:.15g};
static const double evidence_weight[] = {{
    {weights}
}};
_Static_assert(sizeof(evidence_weight)/sizeof(double) == MEV_ALIGNED_DIM, "feature count");

#endif
"""


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = dataset()
    fingerprint, data = extract(rows, args)
    model, report, transform = fit(rows, data)
    (args.out/"evidence_weights.h").write_text(header(fingerprint, model))
    (args.out/"cases.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n")
    report["model"] = {k: np.asarray(v).tolist() for k, v in {**model, **transform}.items()
                       if k != "margin"}
    (args.out/"fit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k: v for k, v in report.items() if k != "model"}, indent=2))
