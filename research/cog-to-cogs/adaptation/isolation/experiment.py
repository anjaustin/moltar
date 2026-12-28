"""Run each four-way comparison in one frozen BF16 model, then verify routing."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subspace import d, p, prepare, save, screen_data, t, vector_hash
from runtime import evaluate, ids_for
from trial import fit, load_file, save_file, set_vectors, vocab, weight_norms


def start(lab):
    tok, bank, meta = prepare(lab)
    data, screen = screen_data(lab, meta)
    folder = lab / "records"
    stats = p.read(folder / "maps.jsonl")
    assert stats["source"] == d.digest_file(d.HERE / "subspace.py")
    assert stats["screen"] == d.digest_file(folder / "screen.jsonl")
    assert stats["frames"] == bank.fingerprints
    assert stats["tensor_file"] == d.digest_file(lab / "directions.safetensors")
    maps = load_file(lab / "directions.safetensors")
    assert set(maps) == set(stats["maps"])
    for k, q in maps.items():
        assert vector_hash(q) == stats["maps"][k]["projection"]
        assert t.allclose(q.T @ q, t.eye(16), atol=1e-6)
    context = dict(source=d.digest_file(__file__), maps=d.digest_file(folder / "maps.jsonl"))
    return tok, bank, data, screen, maps, context


def collect(bank, tok, rows):
    start_time = perf_counter()
    blocks = evaluate(bank.model, tok, rows, 4, d.MODES)
    ids = [{mode: [item["ids"] for item in block] for mode, block in run.items()} for run in blocks]
    pieces = vocab(tok, [x for arm in ids for seqs in arm.values() for x in seqs])
    return dict(ids=ids, pieces=pieces, seconds=perf_counter()-start_time)


def baseline(bank, tok, rows, folder, context):
    bank.cores = None
    frozen = collect(bank, tok, rows)
    bank.set(t.zeros(4, 12, 4, 4))
    repeated = collect(bank, tok, rows)
    assert frozen["ids"] == repeated["ids"] == [frozen["ids"][0]] * 4
    frozen["ids"] = frozen["ids"][0]
    save(folder / "baseline.jsonl", dict(context, **frozen, zero_exact=True))
    print("Frozen and zero-edit replies identical, all four positions.")


def train(lab, bank, tok, data, rows, target, maps, context):
    folder = lab / "records"
    train_rows = d.training(data, target)
    ids_for(tok, train_rows)
    for seed in d.SEEDS:
        names = [f"{target}.{seed}.{arm}" for arm in d.ARMS]
        matrix = t.stack([maps[key] for key in names])
        stem = f"{target}-{seed}"
        path = folder / f"train-{stem}.jsonl"
        result = folder / f"eval-{stem}.jsonl"
        params = lab / f"{stem}.safetensors"
        if not path.exists():
            vec, steps, norms, seconds = fit(bank, tok, train_rows, matrix, seed)
            save_file({"v": vec}, params)
            pieces = vocab(tok, [ids for log in steps for step in log for draws in step["ids"] for ids in draws])
            save(path, dict(context, names=names, steps=steps, norms=norms, seconds=seconds,
                            vectors=vector_hash(vec), pieces=pieces))
            print("Trained", stem, round(seconds, 2), "s", flush=True)
        fitted = p.read(path)
        assert fitted["names"] == names and all(fitted[k] == v for k, v in context.items())
        vec = load_file(params)["v"]
        assert vector_hash(vec) == fitted["vectors"]
        if result.exists():
            assert p.read(result)["train"] == d.digest_file(path)
            continue
        set_vectors(bank, matrix, vec)
        assert weight_norms(bank) == fitted["norms"]
        measurements = collect(bank, tok, rows)
        save(result, dict(context, names=names, train=d.digest_file(path), **measurements))
        print("Evaluated", stem, round(measurements["seconds"], 2), "s", flush=True)


@t.no_grad()
def switches(lab, bank, tok, rows, routes, maps, context):
    """Apply different cores per prompt, checking the offline reconstruction."""
    seed = d.SEEDS[0]
    folder = lab / "records"
    frozen = p.read(folder / "baseline.jsonl")["ids"]
    weights, names, expected = [], [], []
    for target in d.SKILLS:
        stem = f"{target}-{seed}"
        trained = p.read(folder / f"train-{stem}.jsonl")
        measured = p.read(folder / f"eval-{stem}.jsonl")
        vec = load_file(lab / f"{stem}.safetensors")["v"]
        assert vector_hash(vec) == trained["vectors"]
        matrix = t.stack([maps[name] for name in trained["names"]])
        set_vectors(bank, matrix, vec)
        for j in range(2):
            weights.append(bank.cores[j].cpu())
            names.append(trained["names"][j])
            expected.append({mode: [on if route == target else off for on, off, route in
                                    zip(measured["ids"][j][mode], frozen[mode], routes)]
                             for mode in d.MODES})
    start_time = perf_counter()
    actual = [{mode: [] for mode in d.MODES} for _ in names]
    for i in range(0, len(rows), 8):
        cores = [q if name.startswith(route + ".") else t.zeros_like(q)
                 for q, name in zip(weights, names) for route in routes[i:i+8]]
        bank.set(t.stack(cores))
        # evaluate() resets its stream on entry, so offset it by the global batch.
        modes = {k: s + i*1000 if s is not None else None for k, s in d.MODES.items()}
        results = evaluate(bank.model, tok, rows[i:i+8], 4, modes)
        for saved, run in zip(actual, results):
            for mode, seqs in run.items():
                saved[mode].extend(x["ids"] for x in seqs)
    assert actual == expected
    save(folder / "switches.jsonl", dict(context, names=names, token_hash=d.cases.digest(actual),
                                          seconds=perf_counter()-start_time))
    print("Live switching reproduced all", len(rows)*4*len(d.MODES), "replies.")


def run(lab, operation):
    tok, bank, data, screen, maps, context = start(lab)
    rows = d.evaluation(data)
    ids_for(tok, rows)
    if operation == "baseline":
        baseline(bank, tok, rows, lab / "records", context)
    elif operation in d.SKILLS:
        train(lab, bank, tok, data, rows, operation, maps, context)
    elif operation == "switches":
        switches(lab, bank, tok, rows, screen["routes"], maps, context)
    else:
        raise ValueError(operation)
    bank.finish(screen["meta"]["base"])
    print("Frozen BF16 parameter hashes verified.")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
