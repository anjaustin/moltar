"""Recreate the discarded addition edits, requiring exact agreement with the earlier fits."""
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "isolation"))
from subspace import build, d, p, prepare, save, t, vector_hash
from trial import fit, save_file

ARCHIVE = d.HERE / "records"
LEDGER = "7847b109e2886b8197588509cfdb07a2a0da02e53f7c8013a2c6090798e771e0"


def original(lab):
    assert d.digest_file(ARCHIVE / "records.sha256") == LEDGER
    for line in (ARCHIVE / "records.sha256").read_text().splitlines():
        h, name = line.split()
        assert d.digest_file(ARCHIVE / name) == h
    tok, bank, meta = prepare(lab)
    screen = p.read(ARCHIVE / "screen.jsonl")
    assert meta == screen["meta"]
    data = d.panels(screen["versions"])
    assert screen["hashes"] == {k: d.cases.digest(v) for k, v in data.items()}
    geometry = p.read(ARCHIVE / "maps.jsonl")
    assert geometry["frames"] == bank.fingerprints and geometry["blocks"] == bank.blocks
    g = {k: t.tensor(v, dtype=t.float64) for k, v in geometry["gradients"].items()}
    maps, report = build(g, bank.blocks)
    assert report == geometry["maps"]
    return tok, bank, data, maps, meta["base"]


def run(lab):
    tok, bank, data, maps, base = original(lab)
    prompts = d.training(data, "sum")
    params, records = {}, {}
    for seed in d.SEEDS:
        archive = ARCHIVE / f"train-sum-{seed}.jsonl"
        old = p.read(archive)
        names = [f"sum.{seed}.{arm}" for arm in d.ARMS]
        assert old["names"] == names
        matrix = t.stack([maps[k] for k in names])
        start = perf_counter()
        vec, steps, norms, _ = fit(bank, tok, prompts, matrix, seed)
        assert vector_hash(vec) == old["vectors"]
        assert steps == old["steps"] and norms == old["norms"]
        records[str(seed)] = dict(train=d.digest_file(archive), vectors=vector_hash(vec),
                                  steps=d.cases.digest(steps), norms=norms, seconds=perf_counter()-start)
        params[str(seed)] = vec
        print("Exact training replay", seed, "all four methods", flush=True)
    bank.finish(base)
    save_file(params, lab / "coefficients.safetensors")
    save(lab / "records/replay.jsonl", dict(ledger=LEDGER, base=base, source=d.digest_file(__file__),
                                            seeds=records))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
