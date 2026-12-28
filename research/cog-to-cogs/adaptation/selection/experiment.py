"""Matched supervised and contrastive edits; live comparison with an internal zero arm."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boards as b
from boards import f
from live import greedy, p, prepare, reconstruct, save, set_vectors, t, vector_hash, vocab, weight_norms
from trial import load_file, save_file, unit


def projections():
    maps = reconstruct(b.MAPS)
    names = ("direct", "direct", "direct", "protected")
    for name in set(names):
        assert all(t.equal(maps[f"extract.{s}.{name}"], maps[f"extract.307.{name}"]) for s in b.SEEDS)
    return t.stack([maps[f"extract.307.{name}"] for name in names])


def batch(tok, rows):
    prefix, mask = p.inputs(tok, rows)
    choices = [tok.encode(text, add_special_tokens=False) + [p.tasks.EOS]
               for row in rows for text in row["candidates"]]
    labels = t.tensor(choices)
    assert labels.shape == (len(rows)*3, 4)
    assert all(tok.decode(ids[:-1]) == rows[j//3]["candidates"][j%3] for j,ids in enumerate(choices))
    x = t.cat([prefix.repeat_interleave(3, 0), labels[:, :-1]], 1)
    m = t.cat([mask.repeat_interleave(3, 0), t.ones_like(labels[:, :-1])], 1)
    return x, m, labels


def logp(model, inputs, copies):
    """Policy × query × printed option × answer token, EOS included."""
    x, mask, labels = inputs
    out = model(input_ids=x.repeat(copies, 1).to(p.DEVICE),
                attention_mask=mask.repeat(copies, 1).to(p.DEVICE),
                use_cache=False, logits_to_keep=4)
    scores = out.logits.float().cpu().log_softmax(-1)
    lp = scores.gather(2, labels.repeat(copies, 1).unsqueeze(-1)).view(copies, -1, 3, 4)
    assert t.isfinite(lp).all()
    return lp


def objectives(values, truth, shuffle):
    score = values.sum(-1)
    labels = t.tensor([truth, truth, shuffle, truth]).unsqueeze(2)
    reference = score[0].gather(1, labels[0]).squeeze(1)/4
    conditional = score[1:].log_softmax(-1).gather(2, labels[1:]).squeeze(2)
    return t.cat([reference[None, :], conditional], 0)


def fit(bank, rows, batches, matrix, seed):
    v = t.zeros(4, 16)
    velocity = t.zeros_like(v)
    steps = []
    for index, item in enumerate(b.plan(seed, rows)):
        v.requires_grad_()
        gradient = t.zeros_like(v)
        objectives_seen = []
        for side in (0, 1):
            # Accumulate the two versions of a board before taking a step.
            set_vectors(bank, matrix, v)
            lp = logp(bank.model, batches[2*item["block"]+side], 4)
            if index == 0:
                assert t.equal(lp, lp[:1].expand_as(lp))
            part = slice(3*side, 3*side+3)
            objective = objectives(lp, item["target"][part], item["shuffle"][part])
            gradient += t.autograd.grad(objective.mean(1).sum(), v)[0] / 2
            objectives_seen.append(objective.detach())
        assert t.isfinite(gradient).all() and (gradient.norm(dim=1) > 0).all()
        velocity = .8*velocity + unit(gradient)
        v = (.6 * (index+1)/32) * unit(velocity)
        steps.append(dict(item, objective=t.cat(objectives_seen, 1).tolist(),
                          length=gradient.norm(dim=1).tolist(), gradient=vector_hash(gradient),
                          norms=v.norm(dim=1).tolist()))
    set_vectors(bank, matrix, v)
    norms = weight_norms(bank)
    assert all(abs(x-.6) < 1e-5 for x in norms)
    return v, dict(steps=steps, vectors=vector_hash(v), norms=norms)


@t.no_grad()
def evaluate(tok, model, data, baseline):
    n = len(b.POLICIES)
    result = []
    label_ids = {}
    for name in ("train", *b.CORE):
        values, ids = [], []
        rows = data[name]
        for i in range(0, len(rows), 6):
            inputs = batch(tok, rows[i:i+6])
            values.append(logp(model, inputs, n))
            ids.extend(inputs[2].view(-1, 3, 4).tolist())
        label_ids[name] = ids
        joined = t.cat(values, 1)
        if baseline:
            assert t.equal(joined, joined[:1].expand_as(joined))
        result.append((name, joined.tolist()))
    written = {k: greedy(tok, model, data[k], n) for k in (*b.CORE, *b.MONITORS)}
    if baseline:
        assert all(blocks == blocks[:1]*n for blocks in written.values())
    choices = [ids for rows in label_ids.values() for options in rows for ids in options]
    outputs = [seq for blocks in written.values() for group in blocks for seq in group]
    policies = [dict(scores={k:v[i] for k,v in result}, ids={k:v[i] for k,v in written.items()})
                for i in range(n)]
    return dict(runs=policies[:1] if baseline else policies, labels=label_ids,
                pieces=vocab(tok, choices+outputs))


def run(lab, action, seeds):
    lock = b.locked()
    data = b.panels()
    folder = lab/"records"
    tok, bank, meta = prepare(lab)
    assert meta == f.read(b.MAPS/"maps.jsonl")["meta"]
    matrix = projections()
    header = dict(freeze=lock, source=f.sha(__file__), base=meta["base"],
                  projections=[vector_hash(q) for q in matrix])
    if action == "baseline":
        bank.cores = None
        start = perf_counter()
        result = evaluate(tok, bank.model, data, True)
        save(folder/"baseline.jsonl", dict(header, **result, seconds=perf_counter()-start))
        print("Unedited policies agree.", round(perf_counter()-start, 2), "s", flush=True)
    elif action in ("train", "replay", "evaluate"):
        train = data["train"]
        batches = [batch(tok, train[i:i+3]) for i in range(0, len(train), 3)]
        for seed in seeds:
            assert seed in b.SEEDS
            log = folder/f"fit-{seed}.jsonl"
            path = lab/f"v-{seed}.safetensors"
            start = perf_counter()
            if action != "evaluate":
                v, info = fit(bank, train, batches, matrix, seed)
                record = dict(header, seed=seed, **info)
                if action == "train":
                    assert not log.exists() and not path.exists()
                    save_file({"v": v}, path)
                    save(log, dict(record, seconds=perf_counter()-start))
                else:
                    previous = f.read(log)
                    del previous["seconds"]
                    assert previous == record
                    save(folder/f"replay-{seed}.jsonl", dict(header, seed=seed, replay=f.digest(record)))
            else:
                record = f.read(log)
                assert all(record[k] == value for k,value in header.items()) and record["seed"] == seed
                v = load_file(path)["v"]
                assert vector_hash(v) == record["vectors"]
                set_vectors(bank, t.cat([matrix[:1], matrix]), t.cat([t.zeros_like(v[:1]), v]))
                assert weight_norms(bank) == [0.] + record["norms"]
                result = evaluate(tok, bank.model, data, False)
                save(folder/f"eval-{seed}.jsonl", dict(header, seed=seed, fit=f.sha(log),
                                                       **result, seconds=perf_counter()-start))
            print(action, seed, round(perf_counter()-start, 2), "s", flush=True)
    else:
        raise ValueError(action)
    bank.finish(meta["base"])
    print("Frozen parameter hashes match.", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], list(map(int, sys.argv[3:])) or b.SEEDS)
