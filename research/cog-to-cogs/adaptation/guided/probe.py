"""Measure the frozen model, then choose projections using only profile rows."""
from itertools import combinations
from pathlib import Path
from random import Random
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import Bank, batch, cases, evaluate, ids_for, p, save, setup, t


def unit(x):
    return t.nn.functional.normalize(x, dim=-1)


def contrasts(x, correct):
    """Failed minus correct within each family, giving each family a vote."""
    rows = []
    for group, labels in zip(unit(x).chunk(2), correct.chunk(2)):
        if labels.all() or not labels.any():
            rows.append(t.zeros_like(group[0]))
        else:
            rows.append(group[~labels].mean(0) - group[labels].mean(0))
    return t.stack(rows)


def features(bank, tok, rows, profile):
    """Differentiate a sum with one independent core bank per input row."""
    activations, gradients, residuals, losses = [], [], [], []
    for start in range(0, len(rows), 8):
        part = rows[start:start+8]
        ids, mask = batch(tok, part, 1)
        target = ids_for(tok, part)
        zero = t.zeros(len(part), 12, 4, 4, requires_grad=True)
        bank.set(zero)
        if profile:
            bank.activations, bank.residuals = {}, []
        scores = p.logits(bank.model, ids, mask)
        if profile:
            assert len(bank.activations) == 12 and len(bank.residuals) == 16
            activations.append(t.stack([bank.activations[i] for i in range(12)], 1).cpu())
            residuals.append(t.stack(bank.residuals, 1).cpu())
            bank.activations = bank.residuals = None
        first = scores.log_softmax(1).gather(1, target[:, None]).flatten()
        ids, mask = p.append(ids, mask, target)
        second = p.logits(bank.model, ids, mask).log_softmax(1)[:, p.tasks.EOS]
        value = first + second
        g = t.autograd.grad(value.sum(), zero)[0]
        assert t.isfinite(g).all() and g.norm() > 0
        gradients.append(g)
        losses.extend((-value.detach()).tolist())
        bank.cores = None
    join = lambda xs: t.cat(xs).flatten(1).double()
    result = dict(g=join(gradients), nll=losses)
    if profile:
        result.update(a=join(activations), residual=t.cat(residuals).double())
    return result


def locate(blocks, data, labels):
    score = {}
    for key in ("a", "g"):
        x = data[key].reshape(len(labels), 6, 32)
        score[key] = contrasts(x, labels).square().sum((0, 2)).tolist()
    order = sorted(range(6), key=lambda j: (-(score["a"][j] + score["g"][j]), blocks[j]))
    return sorted(blocks[i] for i in order[:2]), score


def gram(rows):
    return rows.T @ rows / len(rows)


def normalized(m):
    return m / m.trace().clamp_min(1e-30)


def positions(blocks, targets):
    return [i for i in range(192) if blocks[i // 32] in targets]


def directions(blocks, selected, data, labels):
    """Return 192 by 16 fixed maps. Exactly two blocks have nonzero support."""
    maps, stats = {}, {}
    alternatives = [list(pair) for pair in combinations(blocks, 2) if list(pair) != selected]

    def informed(targets):
        index = positions(blocks, targets)
        a, g = data["a"][:, index], data["g"][:, index]
        covariance, fisher, behavior = gram(a - a.mean(0)), gram(g), gram(contrasts(g, labels))
        combined = sum(normalized(m) for m in (covariance, fisher, behavior))
        ac, av = t.linalg.eigh(covariance)
        fc, fv = t.linalg.eigh(fisher)
        cc, cv = t.linalg.eigh(combined)
        stats[str(targets)] = dict(activation=ac.tolist(), fisher=fc.tolist(),
                                   combined=cc.tolist(), behavior=float(behavior.trace()))
        return {"A4": av[:, -16:], "A5-high": fv[:, -16:], "A5-low": fv[:, :16],
                "A5-mix": t.cat((fv[:, :8], fv[:, -8:]), 1), "A6": cv[:, -16:]}

    main = informed(selected)
    for seed in cases.SEEDS:
        other = Random(seed).choice(alternatives)
        random_map = t.linalg.qr(t.randn(64, 16, dtype=t.float64,
                                         generator=t.Generator().manual_seed(seed))).Q
        local = dict(main, A3=random_map)
        local["A7-random"] = random_map
        local["A7-guided"] = informed(other)["A6"]
        for arm in cases.ARMS:
            pair = other if arm.startswith("A7") else selected
            q = t.zeros(192, 16)
            q[positions(blocks, pair)] = local[arm].float()
            assert t.allclose(q.T @ q, t.eye(16), atol=1e-6)
            maps[f"{arm}.{seed}"] = (q, pair)
    return maps, stats


def vector_hash(x):
    return p.tasks.digest(x.contiguous().numpy().tobytes())


def describe(maps, test):
    records = {}
    for name, (q, targets) in maps.items():
        seed = name.split(".")[1]
        overlap = (q.T @ maps["A3." + seed][0]).square().sum() / 16
        rows = test.double()
        energy = (rows @ q.double()).square().sum(1)
        total = rows.square().sum(1)
        capture = [float(x.sum() / y.sum()) for x, y in zip(energy.chunk(2), total.chunk(2))]
        records[name] = dict(blocks=targets, projection=vector_hash(q), rank=int(t.linalg.matrix_rank(q)),
                             overlap=float(overlap), capture=capture)
    return records


def profile(lab):
    from safetensors.torch import save_file
    dest = lab / "records"
    tok, meta = setup(lab)
    screen = p.read(dest / "calibration.jsonl")
    assert all(screen["meta"][k] == v for k, v in meta.items())
    start = perf_counter()
    bank = Bank(p.load_model(lab / "lfm"))
    init = perf_counter()
    rows = cases.panel("profile", screen["selected"])
    greedy = evaluate(bank.model, tok, rows, 1, {"greedy": None})[0]["greedy"]
    labels = t.tensor([r["grade"] == "correct" for r in greedy])
    data = features(bank, tok, rows, True)
    residual = contrasts(data.pop("residual"), labels).square().sum(2)
    selected, score = locate(bank.blocks, data, labels)
    profiled = perf_counter()
    maps, spectra = directions(bank.blocks, selected, data, labels)
    save_file({name: q for name, (q, _) in maps.items()}, lab / "maps.safetensors")
    locked = perf_counter()
    # This separate pass is diagnostic only. No projection sees training gradients.
    other = features(bank, tok, cases.panel("train", screen["selected"]), False)
    records = describe(maps, other["g"])
    done = perf_counter()
    bank.finish(screen["base"])
    save(dest / "profile.jsonl", dict(freeze=meta["freeze"], probe=p.file_hash(Path(__file__)),
         frames=bank.fingerprints, modules=bank.names, blocks=bank.blocks, selected=selected,
         greedy=greedy, residual=residual.tolist(), scores=score, spectra=spectra, maps=records,
         maps_hash=p.file_hash(lab / "maps.safetensors"), profile_nll=data["nll"], train_nll=other["nll"],
         seconds=dict(setup=init-start, profile=profiled-init, directions=locked-profiled,
                      diagnostic=done-locked)))
    print("Correct by family", [int(g.sum()) for g in labels.chunk(2)])
    print("Blocks", bank.blocks, "scores", score, "chosen", selected)
    for arm in cases.ARMS:
        values = [records[f"{arm}.{s}"]["capture"] for s in cases.SEEDS]
        print(arm, "mean fraction captured per family", t.tensor(values).mean(0).tolist())
    print("Profile seconds", done - start)


if __name__ == "__main__":
    profile(Path(sys.argv[1]))
