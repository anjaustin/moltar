"""Independent controls on batching and replay of the structural measurements."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import contrasts, describe, directions, features, locate
from runtime import batch, cases, ids_for, p, save, t
from trial import open_run


def check_batch(bank, tok, rows):
    """Vary all other cores while preserving shape, data and position."""
    rng = t.Generator().manual_seed(317)
    cores = t.randn(4, 12, 4, 4, generator=rng) * 0.03
    cores[0].zero_()

    def call(x, index=None):
        ids, mask = batch(tok, rows, len(x))
        y = ids_for(tok, rows).repeat(len(x))[:, None]
        x = x.detach().requires_grad_()
        bank.set(x)
        scores = p.logits(bank.model, ids, mask)
        objective = scores.log_softmax(1).gather(1, y).reshape(len(x), -1)
        loss = objective.sum() if index is None else objective[index].sum()
        grad = t.autograd.grad(loss, x)[0]
        return scores.detach().view(len(x), len(rows), -1), grad

    logits, grad = call(cores)
    deltas = []
    for i in range(4):
        copy = cores[i:i+1].repeat(4, 1, 1, 1)
        scores, diff = call(copy, i)
        assert t.equal(scores[i], logits[i]) and t.equal(diff[i], grad[i])
        diff[i].zero_()
        assert not diff.any(), "another policy received a gradient"
        single, g = call(cores[i:i+1])
        deltas.append(dict(logits=float((single[0] - logits[i]).abs().max()),
                           gradients=float((g[0] - grad[i]).abs().max()),
                           greedy_matches=int((single[0].argmax(1) == logits[i].argmax(1)).sum())))
    bank.cores = None
    return deltas


def audit(lab):
    tok, screen, bank, original = open_run(lab)
    folder = lab / "records"
    profile = p.read(folder / "profile.jsonl")
    start = perf_counter()
    drift = check_batch(bank, tok, cases.panel("calibration", screen["selected"])[:4])
    print("Fixed-shape logits and gradients exact, cross-policy derivatives zero.", drift, flush=True)
    rows = cases.panel("profile", screen["selected"])
    data = features(bank, tok, rows, True)
    labels = t.tensor([r["grade"] == "correct" for r in profile["greedy"]])
    residual = contrasts(data.pop("residual"), labels).square().sum(2)
    selected, scores = locate(bank.blocks, data, labels)
    assert residual.tolist() == profile["residual"] and scores == profile["scores"]
    assert selected == profile["selected"] and data["nll"] == profile["profile_nll"]
    maps, spectra = directions(bank.blocks, selected, data, labels)
    assert spectra == profile["spectra"] and all(t.equal(q, original[k]) for k, (q, _) in maps.items())
    train = features(bank, tok, cases.panel("train", screen["selected"]), False)
    assert describe(maps, train["g"]) == profile["maps"] and train["nll"] == profile["train_nll"]
    bank.finish(screen["base"])
    # Decimal round trips of single-precision features; no parameters or model weights.
    def packed(matrix):
        rows = [[float(format(x, ".9g")) for x in row] for row in matrix.tolist()]
        assert t.equal(t.tensor(rows), matrix.float())
        return rows

    save(folder / "probes.jsonl", dict(a=packed(data["a"]), g=packed(data["g"]),
         diagnostic=packed(train["g"]), profile=p.file_hash(folder / "profile.jsonl")))
    save(folder / "audit.jsonl", dict(source=p.file_hash(Path(__file__)), fixed_shape_exact=True,
         cross_policy_zero=True, single_policy_drift=drift, replay_exact=True, seconds=perf_counter()-start))
    print("Profile, gradient probes and all 40 projections reproduced exactly.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
