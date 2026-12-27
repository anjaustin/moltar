"""Matched P2 sweeps. Each of four policies owns one independent 16-vector."""
import argparse
from pathlib import Path
from random import Random
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import unit, vector_hash
from runtime import Bank, cases, evaluate, ids_for, p, sample_draws, save, setup, t
from safetensors.torch import load_file, save_file

GROUPS = (("A3", "A6", "A7-random", "A7-guided"), ("A4", "A5-high", "A5-low", "A5-mix"))
assert sorted(sum(GROUPS, ())) == sorted(cases.ARMS)


def open_run(lab):
    tok, meta = setup(lab)
    folder = lab / "records"
    screen = p.read(folder / "calibration.jsonl")
    profile = p.read(folder / "profile.jsonl")
    assert all(screen["meta"][k] == v for k, v in meta.items())
    assert profile["freeze"] == meta["freeze"]
    assert profile["probe"] == p.file_hash(cases.HERE / "probe.py")
    assert profile["maps_hash"] == p.file_hash(lab / "maps.safetensors")
    maps = load_file(lab / "maps.safetensors")
    assert len(maps) == 40
    for key, q in maps.items():
        assert vector_hash(q) == profile["maps"][key]["projection"]
        assert t.allclose(q.T @ q, t.eye(16), atol=1e-6)
    model = p.load_model(lab / "lfm")
    assert cases.digest(p.frozen_signature(model)) == screen["base"]
    bank = Bank(model)
    assert profile["frames"] == bank.fingerprints and profile["modules"] == bank.names
    return tok, screen, bank, maps


def set_vectors(bank, maps, v):
    cores = t.bmm(maps, v[:, :, None]).reshape(len(v), 12, 4, 4)
    assert t.allclose(cores.detach().flatten(1).norm(dim=1), v.detach().norm(dim=1), atol=1e-6)
    bank.set(cores)


def weight_norms(bank):
    """Measure actual elementwise updates, independently of the core norm."""
    totals = t.zeros(len(bank.cores), dtype=t.float64)
    for j, (u, vt) in enumerate(bank.frames):
        for k, core in enumerate(bank.cores[:, j].detach().cpu()):
            if core.any():
                totals[k] += (u.cpu().double() @ core.double() @ vt.cpu().double()).square().sum()
    return totals.sqrt().tolist()


def fit(bank, tok, rows, maps, seed):
    order = list(rows)
    Random(seed).shuffle(order)
    rngs = [t.Generator().manual_seed(seed) for _ in maps]
    v = t.zeros(len(maps), 16)
    velocity = t.zeros_like(v)
    steps = [[] for _ in maps]
    start = perf_counter()
    for j in range(16):
        part = order[4*j:4*j+4]
        v.requires_grad_()
        set_vectors(bank, maps, v)
        objective, replies = sample_draws(bank.model, tok, part, rngs)
        if not j:
            assert all(block == replies[0] for block in replies)
        grad = t.autograd.grad(objective.sum(), v)[0]
        assert t.isfinite(grad).all()
        velocity = 0.8 * velocity + unit(grad)
        v = (0.6 * (j+1) / 16) * unit(velocity)
        for k, block in enumerate(replies):
            hits = [sum(x["grade"] == "correct" for x in draws) for draws in block]
            log = dict(i=[r["i"] for r in part], ids=[[x["ids"] for x in draws] for draws in block],
                       hits=hits, gradient=float(grad[k].norm()), norm=float(v[k].norm()))
            if all(n in (0, 4) for n in hits):
                assert log["gradient"] == 0
            steps[k].append(log)
    elapsed = perf_counter() - start
    set_vectors(bank, maps, v)
    norms = weight_norms(bank)
    assert all(abs(n-0.6) < 1e-5 for n in norms), norms
    return v, steps, norms, elapsed


def evaluation(bank, tok, count):
    rows = [r for split in ("dev", "transfer", "retention") for r in cases.panel(split)]
    ids_for(tok, rows)
    start = perf_counter()
    replies = evaluate(bank.model, tok, rows, count)
    return [{mode: [x["ids"] for x in block] for mode, block in run.items()}
            for run in replies], perf_counter() - start


def vocab(tok, outputs):
    """Retain token pieces for every recorded sequence and verify round trips."""
    pieces = {}
    for ids in outputs:
        content = ids[:-1] if ids[-1] == p.tasks.EOS else ids
        for i in ids:
            if str(i) not in pieces:
                pieces[str(i)] = tok.decode([i], clean_up_tokenization_spaces=False)
        assert tok.decode(content, clean_up_tokenization_spaces=False) == "".join(pieces[str(i)] for i in content)
    return pieces


def run(lab, action, seeds, groups):
    tok, screen, bank, maps = open_run(lab)
    rows = cases.panel("train", screen["selected"])
    ids_for(tok, rows)
    folder = lab / "records"
    meta = dict(trial=p.file_hash(Path(__file__)), profile=p.file_hash(folder / "profile.jsonl"),
                freeze=cases.locked())
    if action == "baseline":
        # Identical batch shape and decoding streams, with and without the hooks.
        bank.cores = None
        original, seconds = evaluation(bank, tok, 4)
        bank.set(t.zeros(4, 12, 4, 4))
        repeat, _ = evaluation(bank, tok, 4)
        assert original == repeat == [original[0]] * 4
        pieces = vocab(tok, [ids for block in original[0].values() for ids in block])
        save(folder / "baseline.jsonl", dict(meta, ids=original[0], seconds=seconds, pieces=pieces,
                                              zero_exact=True))
    else:
        for seed in seeds:
            for group in groups:
                names = [f"{a}.{seed}" for a in GROUPS[group]]
                matrix = t.stack([maps[n] for n in names])
                file = folder / f"fit-{seed}-{group}.jsonl"
                params = lab / f"v-{seed}-{group}.safetensors"
                out = folder / f"eval-{seed}-{group}.jsonl"
                if action in ("fit", "both") and not file.exists():
                    vec, steps, norms, seconds = fit(bank, tok, rows, matrix, seed)
                    save_file({"v": vec}, params)
                    pieces = vocab(tok, [ids for log in steps for step in log
                                         for draws in step["ids"] for ids in draws])
                    record = dict(meta, names=names, steps=steps, norms=norms, seconds=seconds,
                                  vectors=vector_hash(vec), pieces=pieces)
                    save(file, record)
                    print("Trained", seed, group, round(seconds, 2), "s", flush=True)
                record = p.read(file)
                assert all(record[k] == val for k, val in meta.items()) and record["names"] == names
                vec = load_file(params)["v"]
                assert vector_hash(vec) == record["vectors"]
                if action == "fit":
                    continue
                if out.exists():
                    assert p.read(out)["fit"] == p.file_hash(file)
                    continue
                set_vectors(bank, matrix, vec)
                assert weight_norms(bank) == record["norms"]
                outputs, seconds = evaluation(bank, tok, len(names))
                pieces = vocab(tok, [ids for run in outputs for block in run.values() for ids in block])
                save(out, dict(meta, names=names, ids=outputs, fit=p.file_hash(file),
                               seconds=seconds, pieces=pieces))
                print("Evaluated", seed, group, round(seconds, 2), "s", flush=True)
    bank.finish(screen["base"])
    print("Frozen weights verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    parser.add_argument("action", choices=["baseline", "fit", "eval", "both"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=cases.SEEDS, default=cases.SEEDS)
    parser.add_argument("--groups", nargs="+", type=int, choices=(0, 1), default=(0, 1))
    args = parser.parse_args()
    run(args.lab, args.action, args.seeds, args.groups)
