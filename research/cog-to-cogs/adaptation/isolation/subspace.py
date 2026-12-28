"""Remove high-sensitivity directions of the other skills before fitting."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen import d, prepare, p, save, t
from probe import features, gram, positions, vector_hash
from safetensors.torch import save_file


def basis(fisher, exclude=None):
    """The top 16 directions inside an orthogonal complement, in FP64."""
    if exclude is None:
        span = t.eye(64, dtype=t.float64)
    else:
        assert exclude.shape == (64, 16) and t.linalg.matrix_rank(exclude) == 16
        span = t.linalg.qr(exclude, mode="complete").Q[:, 16:]
    vals, vecs = t.linalg.eigh(span.T @ fisher @ span)
    assert vals[-16] > 0
    return span @ vecs[:, -16:]


def noise(seed):
    return t.randn(64, 16, dtype=t.float64, generator=t.Generator().manual_seed(seed))


def build(gradients, blocks):
    fisher = {name: gram(x) for name, x in gradients.items()}
    top = {name: t.linalg.eigh(f).eigenvectors[:, -8:] for name, f in fisher.items()}
    maps, reports = {}, {}
    for target, other in zip(d.SKILLS, reversed(d.SKILLS)):
        excluded = t.cat((top[other], top["copy"]), dim=1)
        direct = basis(fisher[target])
        protected = basis(fisher[target], excluded)
        assert (protected.T @ excluded).abs().max() < 1e-10
        for seed in d.SEEDS:
            sham = basis(fisher[target], noise(seed + 1000))
            random = t.linalg.qr(noise(seed)).Q
            for name, q in zip(d.ARMS, (direct, protected, sham, random)):
                key = f"{target}.{seed}.{name}"
                full = t.zeros(192, 16)
                full[positions(blocks, [2, 14])] = q.float()
                assert t.allclose(full.T @ full, t.eye(16), atol=1e-6)
                maps[key] = full
                capture = {k: float((g @ q).square().sum()/g.square().sum()) for k, g in gradients.items()}
                reports[key] = dict(projection=vector_hash(full), capture=capture,
                                    overlap=float((q.T @ direct).square().sum()/16),
                                    leakage=float((q.float().T @ excluded.float()).abs().max()))
    return maps, reports


def screen_data(lab, meta):
    screen = p.read(lab / "records/screen.jsonl")
    assert screen["meta"] == meta and screen["versions"] == d.choose(screen["results"])
    data = d.panels(screen["versions"])
    assert screen["hashes"] == {k: d.cases.digest(x) for k, x in data.items()}
    return data, screen


def measure(lab):
    tok, bank, meta = prepare(lab)
    data, _ = screen_data(lab, meta)
    start = perf_counter()
    rows = data["profile"]
    measurements = features(bank, tok, rows, False)
    g = measurements["g"][:, positions(bank.blocks, [2, 14])]
    gradients = {family: g[[i for i, r in enumerate(rows) if r["family"] == family]]
                 for family in (*d.SKILLS, "copy")}
    measured = perf_counter()
    maps, reports = build(gradients, bank.blocks)
    save_file(maps, lab / "directions.safetensors")
    done = perf_counter()
    bank.finish(meta["base"])
    save(lab / "records/maps.jsonl", dict(source=d.digest_file(__file__),
         screen=d.digest_file(lab / "records/screen.jsonl"), blocks=bank.blocks,
         frames=bank.fingerprints, nll=measurements["nll"], maps=reports,
         gradients={k: x.tolist() for k, x in gradients.items()},
         tensor_file=d.digest_file(lab / "directions.safetensors"),
         seconds=dict(gradients=measured-start, maps=done-measured)))
    print("Measured", len(rows), "prompts; built", len(maps), "matched maps in", done-start, "s")
    describe(reports)


def describe(reports):
    for target in d.SKILLS:
        for arm in d.ARMS:
            block = [reports[f"{target}.{seed}.{arm}"] for seed in d.SEEDS]
            print(target, arm, "mean fraction of squared gradient captured",
                  {k: round(sum(m["capture"][k] for m in block)/len(block), 5)
                   for k in (*d.SKILLS, "copy")})


def reconstruct(folder):
    t.set_num_threads(4)
    record = p.read(folder / "maps.jsonl")
    assert record["source"] == d.digest_file(__file__)
    gradients = {k: t.tensor(record["gradients"][k], dtype=t.float64) for k in (*d.SKILLS, "copy")}
    _, reports = build(gradients, record["blocks"])
    assert reports == record["maps"]
    print("Reconstructed every map, projection digest and energy fraction")
    describe(reports)


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(Path(sys.argv[2]))
    elif sys.argv[1] == "reconstruct":
        reconstruct(Path(sys.argv[2]) if len(sys.argv) > 2 else d.HERE / "records")
    else:
        raise SystemExit("Use measure LAB or reconstruct [RECORDS]")
