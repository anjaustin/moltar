"""Fresh fixed-shape scores and live checks of all four routing rules."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import challenge as c
from rebuild import d, original, save, t, vector_hash
from runtime import evaluate
from trial import load_file, set_vectors, vocab, weight_norms


def parameters(lab, bank, maps, seed):
    names = [f"sum.{seed}.{arm}" for arm in d.ARMS]
    fit = c.read(c.ARCHIVE, f"train-sum-{seed}")
    params = load_file(lab / "coefficients.safetensors")[str(seed)]
    assert names == fit["names"] and vector_hash(params) == fit["vectors"]
    set_vectors(bank, t.stack([maps[name] for name in names]), params)
    assert weight_norms(bank) == fit["norms"]


def score(model, tok, rows):
    start = perf_counter()
    ids = [{m: [] for m in c.MODES} for _ in range(4)]
    for i in range(0, len(rows), c.N):
        result = evaluate(model, tok, rows[i:i+c.N], 4, c.MODES)
        for dest, run in zip(ids, result):
            for mode, replies in run.items():
                dest[mode].extend(r["ids"] for r in replies)
    pieces = vocab(tok, [seq for arm in ids for block in arm.values() for seq in block])
    return dict(ids=ids, pieces=pieces, seconds=perf_counter()-start)


def live(lab, bank, tok, maps, rows):
    """Switch per prompt in the forward pass, then compare with the offline selection."""
    folder = lab / "records"
    seed = d.SEEDS[0]
    parameters(lab, bank, maps, seed)
    edit = bank.cores[0].cpu()
    off = t.zeros_like(edit)
    frozen = c.read(folder, "frozen")["ids"]
    active = c.read(folder, f"eval-{seed}")["ids"][0]
    state = c.read(folder, "probe")["state"]
    switches = {k: [r[k] for r in rows] for k in ("lexical", "exact", "addition")}
    switches["state"] = [x[0] > max(x[1:]) for x in state]
    assert all(len(b) == len(rows) for b in switches.values())
    expected = [{m: [active[m][i] if on else frozen[m][i] for i, on in enumerate(flags)]
                 for m in c.MODES} for flags in switches.values()]
    start = perf_counter()
    actual = [{m: [] for m in c.MODES} for _ in switches]
    for i in range(0, len(rows), 8):
        bank.set(t.stack([edit if on else off for flags in switches.values() for on in flags[i:i+8]]))
        streams = {m: None if s is None else s + 1000*(i % c.N) for m, s in c.MODES.items()}
        group = evaluate(bank.model, tok, rows[i:i+8], 4, streams)
        for dest, run in zip(actual, group):
            for m, items in run.items():
                dest[m].extend(x["ids"] for x in items)
    assert actual == expected
    return dict(seed=seed, routes=list(switches), tokens=c.digest(actual), seconds=perf_counter()-start)


def run(lab, actions):
    folder = lab / "records"
    context = dict(lock=c.locked(), source=c.sha(__file__))
    rows = c.questions()
    tok, bank, _, maps, base = original(lab)
    for action in actions:
        if action == "frozen":
            bank.cores = None
            result = score(bank.model, tok, rows)
            assert result["ids"] == [result["ids"][0]]*4
            result["ids"] = result["ids"][0]
        elif action == "live":
            result = live(lab, bank, tok, maps, rows)
        else:
            seed = int(action)
            assert seed in d.SEEDS
            parameters(lab, bank, maps, seed)
            result = score(bank.model, tok, rows)
            result.update(seed=seed, replay=c.sha(folder / "replay.jsonl"), arms=d.ARMS)
            action = f"eval-{seed}"
        save(folder / f"{action}.jsonl", dict(context, **result))
        print(action, round(result["seconds"], 2), "s", flush=True)
    bank.finish(base)
    print("Frozen BF16 hashes unchanged.", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:])
