"""Paired cached generation, four independent policies in one batch."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn import d, fitted, p, prepare, reconstruct, save, t
from trial import vocab
import controls


def draw(scores, ids, uniform):
    """Apply the publisher's sampler with shared uniforms, including top-k ties."""
    seen = scores.gather(1, ids)
    penalized = t.where(seen < 0, seen * 1.05, seen / 1.05)
    scores.scatter_(1, ids, t.where(ids == 0, seen, penalized))
    # Only sort candidates. Fall back to all logits if a tie could spill over.
    best, index = scores.topk(128, dim=1)
    threshold = best[:, 49:50]
    if (best[:, -1:] == threshold).any():
        index = t.arange(scores.size(1)).expand_as(scores)
        best = scores
    else:
        index = index.sort(dim=1).values
        best = scores.gather(1, index)
    probs = (best.masked_fill(best < threshold, -t.inf).double() / .1).softmax(1)
    cdf = probs.cumsum(1)
    assert (cdf[:, -1] - 1).abs().max() < 1e-10
    choice = (cdf <= uniform[:, None]).sum(1)
    return index.gather(1, choice[:, None]).flatten()


@t.no_grad()
def generate(bank, tok, rows, *, profile=False, route=None):
    """The batch contains arm, decoder stream, then prompt, in that order."""
    modes = ["greedy"] if profile else list(d.MODES)
    streams = [t.rand(len(rows), d.CAP, dtype=t.float64, generator=t.Generator().manual_seed(s))
               for s in d.MODES.values() if s is not None]
    runs = [{m: [] for m in modes} for _ in d.ARMS]
    for start in range(0, len(rows), 16):
        part = rows[start:start+16]
        n = len(part)
        ids, mask = p.inputs(tok, part)
        ids, mask = ids.repeat(4, 1), mask.repeat(4, 1)
        width = ids.size(1)
        if route is not None:
            cores = route[:, start:start+n].flatten(0, 1)
            bank.set(cores)
        out = bank.model(input_ids=ids.to(p.DEVICE), attention_mask=mask.to(p.DEVICE),
                         use_cache=True, logits_to_keep=1)
        repeat = t.arange(4*n).reshape(4, n).repeat(1, len(modes)).flatten()
        if not profile:
            out.cache.reorder_cache(repeat)
            if route is not None:
                bank.set(cores[repeat])
        scores = out.logits[:, -1].float().cpu()[repeat]
        ids, mask = ids[repeat], mask[repeat]
        ended = t.zeros(len(ids), dtype=t.bool)
        for step in range(d.CAP):
            table = scores.view(4, len(modes), n, -1)
            token = table[:, 0].argmax(-1)
            if not profile:
                sample = table[:, 1:].reshape(8*n, -1)
                prefix = ids.view(4, 3, n, -1)[:, 1:].reshape(8*n, -1)
                u = t.cat([x[start:start+n, step] for x in streams]).repeat(4)
                token = t.cat([token, draw(sample, prefix, u).reshape(4, 2*n)], 1)
            token = token.flatten()
            ids, mask = p.append(ids, mask, token)
            ended |= token.eq(p.tasks.EOS)
            if ended.all() or step+1 == d.CAP:
                break
            out = bank.model(input_ids=token[:, None].to(p.DEVICE), attention_mask=mask.to(p.DEVICE),
                             cache=out.cache, use_cache=True, logits_to_keep=1)
            scores = out.logits[:, -1].float().cpu()
        for run, block in zip(runs, ids[:, width:].reshape(4, len(modes), n, -1).tolist()):
            for mode, seqs in zip(modes, block):
                run[mode].extend(x[:x.index(p.tasks.EOS)+1] if p.tasks.EOS in x else x for x in seqs)
    return runs


def pieces(tok, runs, profiles):
    return vocab(tok, [s for run in runs for seqs in run.values() for s in seqs] +
                 [s for seqs in profiles.values() for s in seqs])


def hit(tok, rows, seqs):
    result = []
    for row, seq in zip(rows, seqs):
        ended = seq[-1] == p.tasks.EOS
        text = tok.decode(seq[:-1] if ended else seq, clean_up_tokenization_spaces=False)
        result.append(d.grade(row, text, ended)["hit"])
    return result


def baseline(bank, tok, data, rows, folder, context):
    start = perf_counter()
    bank.cores = None
    ids = generate(bank, tok, rows)
    assert ids == [ids[0]] * 4
    profiles = {}
    for k, part in data["profile"].items():
        replies = generate(bank, tok, part, profile=True)
        assert replies == [replies[0]] * 4
        profiles[k] = replies[0]["greedy"]
    bank.set(t.zeros(4, 12, 4, 4))
    assert generate(bank, tok, rows) == ids
    save(folder/"baseline.jsonl", dict(context, ids=ids[0], profiles=profiles,
         pieces=pieces(tok, ids[:1], profiles), zero_exact=True, seconds=perf_counter()-start))
    print("All four frozen and zero-edit batches identical.", flush=True)


def evaluate(lab, tok, bank, data, rows, folder, context, maps, frozen, target, seed):
    path = folder/f"eval-{target}-{seed}.jsonl"
    train = fitted(lab, bank, maps, target, seed)
    if path.exists():
        saved = d.read(path)
        assert saved["train"] == train and all(saved[k] == v for k, v in context.items())
        return
    start = perf_counter()
    profile = data["profile"][target]
    calibration = generate(bank, tok, profile, profile=True)[1]["greedy"]
    net = controls.calibrate([r["prompt"] for r in profile], hit(tok, profile, frozen["profiles"][target]),
                             hit(tok, profile, calibration))
    ids = generate(bank, tok, rows)
    seconds = perf_counter()-start
    save(path, dict(context, train=train, ids=ids, calibration=calibration, net=net,
                    pieces=pieces(tok, ids, {target: calibration}), seconds=seconds))
    print("Evaluated", target, seed, round(seconds, 2), "s", flush=True)


def switches(lab, tok, bank, rows, folder, maps, context, frozen):
    """Three single-specialist benefit switches and one combined contract switch."""
    route = t.zeros(4, len(rows), 12, 4, 4)
    expected = [{mode: list(frozen["ids"][mode]) for mode in d.MODES} for _ in d.ARMS]
    seed = d.SEEDS[0]
    for j, target in enumerate(d.TARGETS):
        train = fitted(lab, bank, maps, target, seed)
        measured = d.read(folder/f"eval-{target}-{seed}.jsonl")
        assert measured["train"] == train
        core = bank.cores[1].cpu()
        for i, row in enumerate(rows):
            if controls.identify(row["prompt"]) != target:
                continue
            for slot in ([j, 3] if controls.activate(row["prompt"], target, measured["net"]) else [3]):
                route[slot, i] = core
                for mode in d.MODES:
                    expected[slot][mode][i] = measured["ids"][1][mode][i]
    start = perf_counter()
    actual = generate(bank, tok, rows, route=route)
    assert actual == expected
    save(folder/"switches.jsonl", dict(context, token_hash=d.digest(actual), seconds=perf_counter()-start))
    print("Live switching matched", len(rows)*12, "replies.")


def run(lab, action):
    d.locked()
    data = d.panels()
    rows = d.evaluation(data)
    folder = lab/"records"
    tok, bank, meta = prepare(lab)
    if action == "baseline":
        baseline(bank, tok, data, rows, folder, dict(freeze=d.locked(), source=d.sha(__file__)))
    else:
        maps = reconstruct(folder)
        assert d.read(folder/"maps.jsonl")["meta"] == meta
        frozen = d.read(folder/"baseline.jsonl")
        assert frozen["freeze"] == d.locked() and frozen["source"] == d.sha(__file__)
        context = dict(source=d.sha(__file__), baseline=d.sha(folder/"baseline.jsonl"))
        if action == "switches":
            switches(lab, tok, bank, rows, folder, maps, context, frozen)
        else:
            assert action in (*d.TARGETS, "all")
            for seed in d.SEEDS:
                for name in d.TARGETS:
                    if action in (name, "all"):
                        evaluate(lab, tok, bank, data, rows, folder, context, maps, frozen, name, seed)
    bank.finish(meta["base"])
    print("Frozen parameter hashes match.")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
