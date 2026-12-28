"""Measure full-reference sensitivities and fit matched, isolated 16-vectors."""
from pathlib import Path
from random import Random
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"isolation")]
import panel as d
from subspace import basis, gram, noise, p, positions, prepare, save, t, vector_hash
from trial import load_file, save_file, set_vectors, unit, weight_norms


def objective(bank, tok, rows, copies):
    """Predict each answer token from the preceding prefix, including final EOS."""
    ids, mask = p.inputs(tok, rows)
    answers = [tok.encode(d.target(r), add_special_tokens=False) + [p.tasks.EOS] for r in rows]
    assert all(tok.decode(a[:-1]) == d.target(r) for a, r in zip(answers, rows))
    assert len(set(map(len, answers))) == 1
    gold = t.tensor(answers)
    n = gold.size(1)
    ids = t.cat((ids, gold[:, :-1]), 1).repeat(copies, 1)
    mask = t.cat((mask, t.ones_like(gold[:, :-1])), 1).repeat(copies, 1)
    out = bank.model(input_ids=ids.to(p.DEVICE), attention_mask=mask.to(p.DEVICE),
                     use_cache=False, logits_to_keep=n).logits.float().cpu()
    logp = out.log_softmax(-1).gather(2, gold.repeat(copies, 1).unsqueeze(2))
    return logp.mean(1).reshape(copies, len(rows))


def build(gradients, blocks):
    fisher = {k: gram(g) for k, g in gradients.items()}
    top = {k: t.linalg.eigh(f).eigenvectors[:, -8:] for k, f in fisher.items()}
    maps, info = {}, {}
    for target in d.TARGETS:
        excluded = t.cat([top[k] for k in d.TARGETS if k != target], 1)
        direct = basis(fisher[target])
        protected = basis(fisher[target], excluded)
        assert (protected.T @ excluded).abs().max() < 1e-10
        for seed in d.SEEDS:
            sham = basis(fisher[target], noise(seed + 1000))
            random = t.linalg.qr(noise(seed)).Q
            for arm, q in zip(d.ARMS, (direct, protected, sham, random)):
                key = f"{target}.{seed}.{arm}"
                full = t.zeros(192, 16)
                full[positions(blocks, [2, 14])] = q.float()
                assert t.allclose(full.T @ full, t.eye(16), atol=1e-6)
                maps[key] = full
                capture = {k: float((g @ q).square().sum()/g.square().sum())
                           for k, g in gradients.items()}
                info[key] = dict(projection=vector_hash(full), capture=capture,
                                 leakage=float((q.float().T @ excluded.float()).abs().max()))
    return maps, info


def measure(tok, bank, meta, folder, profiles):
    start = perf_counter()
    gradients, losses = {}, {}
    for name, rows in profiles.items():
        parts, losses[name] = [], []
        for i in range(0, len(rows), 8):
            zero = t.zeros(8, 12, 4, 4, requires_grad=True)
            bank.set(zero)
            score = objective(bank, tok, rows[i:i+8], 1)[0]
            grad = t.autograd.grad(score.sum(), zero)[0]
            assert t.isfinite(grad).all()
            parts.append(grad.flatten(1)[:, positions(bank.blocks, [2, 14])].double())
            losses[name].extend((-score.detach()).tolist())
        gradients[name] = t.cat(parts)
    maps, info = build(gradients, bank.blocks)
    save(folder/"maps.jsonl", dict(freeze=d.locked(), source=d.sha(__file__), meta=meta,
         blocks=bank.blocks, frames=bank.fingerprints, maps=info, nll=losses,
         gradients={k: v.tolist() for k, v in gradients.items()}, seconds=perf_counter()-start))
    print("Locked", len(maps), "projection assignments.", flush=True)


def reconstruct(folder):
    t.set_num_threads(4)
    record = d.read(folder/"maps.jsonl")
    assert record["freeze"] == d.locked() and record["source"] == d.sha(__file__)
    gradients = {k: t.tensor(record["gradients"][k], dtype=t.float64) for k in d.TARGETS}
    maps, info = build(gradients, record["blocks"])
    assert info == record["maps"]
    return maps


def fit(bank, tok, rows, matrix, seed):
    order = list(range(len(rows)))
    Random(seed).shuffle(order)
    steps = []
    v = t.zeros(4, 16)
    velocity = t.zeros_like(v)
    for j in range(16):
        indices = order[4*j:4*j+4]
        v.requires_grad_()
        set_vectors(bank, matrix, v)
        score = objective(bank, tok, [rows[i] for i in indices], 4)
        if j == 0:
            assert t.equal(score, score[:1].expand_as(score))
        grad = t.autograd.grad(score.mean(1).sum(), v)[0]
        assert t.isfinite(grad).all()
        velocity = 0.8 * velocity + unit(grad)
        v = (0.6 * (j+1) / 16) * unit(velocity)
        steps.append(dict(indices=indices, nll=(-score.detach()).tolist(), gradient=vector_hash(grad),
                          length=grad.norm(dim=1).tolist(), norm=v.norm(dim=1).tolist()))
    set_vectors(bank, matrix, v)
    norms = weight_norms(bank)
    assert all(abs(x - .6) < 1e-5 for x in norms)
    return v, dict(steps=steps, norms=norms, vectors=vector_hash(v))


def fitted(lab, bank, maps, target, seed):
    path = lab/f"records/train-{target}-{seed}.jsonl"
    names = [f"{target}.{seed}.{arm}" for arm in d.ARMS]
    record = d.read(path)
    assert record["names"] == names and record["maps"] == d.sha(lab/"records/maps.jsonl")
    assert record["source"] == d.sha(__file__)
    v = load_file(lab/f"{target}-{seed}.safetensors")["v"]
    assert vector_hash(v) == record["vectors"]
    set_vectors(bank, t.stack([maps[k] for k in names]), v)
    assert weight_norms(bank) == record["norms"]
    return d.sha(path)


def run(lab, replay):
    d.locked()
    data = d.panels()
    folder = lab/"records"
    tok, bank, meta = prepare(lab)
    if not (folder/"maps.jsonl").exists() and not replay:
        measure(tok, bank, meta, folder, data["profile"])
    assert d.read(folder/"maps.jsonl")["meta"] == meta
    maps = reconstruct(folder)
    for seed in d.SEEDS:
        for name in d.TARGETS:
            path = folder/f"train-{name}-{seed}.jsonl"
            if not replay and path.exists():
                fitted(lab, bank, maps, name, seed)
                continue
            names = [f"{name}.{seed}.{arm}" for arm in d.ARMS]
            start = perf_counter()
            v, result = fit(bank, tok, data["train"][name], t.stack([maps[k] for k in names]), seed)
            result.update(names=names, source=d.sha(__file__), maps=d.sha(folder/"maps.jsonl"))
            seconds = perf_counter()-start
            if replay:
                original = d.read(path)
                del original["seconds"]
                assert original == result
            else:
                save_file({"v": v}, lab/f"{name}-{seed}.safetensors")
                save(path, dict(result, seconds=seconds))
            print("Replayed" if replay else "Trained", name, seed, round(seconds, 2), flush=True)
    bank.finish(meta["base"])
    print("All 60 fits verified; frozen parameter hashes match.")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] == ["--replay"])
