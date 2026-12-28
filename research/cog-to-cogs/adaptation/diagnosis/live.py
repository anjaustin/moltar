"""Single-turn generation, exact option scoring and a replay of the extraction edits."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases_transit as c
from cases_transit import f
from learn import fit, p, prepare, reconstruct, save, set_vectors, t, vector_hash, weight_norms
from trial import vocab


def inputs(tok, part):
    dialogs = []
    for row in part:
        turns = [dict(role="system", content=row["system"])] if row["system"] else []
        turns.append(dict(role="user", content=row["prompt"]))
        dialogs.append(turns)
    data = tok.apply_chat_template(dialogs, add_generation_prompt=True, tokenize=True,
                                   return_tensors="pt", padding=True, pad_to_multiple_of=8)
    ids, mask = data["input_ids"], data["attention_mask"]
    prefix = t.tensor([tok.encode(r["prefix"], add_special_tokens=False) for r in part], dtype=t.long)
    assert all(tok.decode(seq) == r["prefix"] for seq, r in zip(prefix.tolist(), part))
    return t.cat((ids, prefix), 1), t.cat((mask, t.ones_like(prefix)), 1), prefix.size(1)


@t.no_grad()
def greedy(tok, model, rows, copies):
    result = [[] for _ in range(copies)]
    for i in range(0, len(rows), 16):
        x, m, prefix = inputs(tok, rows[i:i+16])
        x, m = x.repeat(copies, 1), m.repeat(copies, 1)
        start = x.size(1)-prefix
        done = t.zeros(len(x), dtype=t.bool)
        cache = None
        for step in range(f.CAP-prefix):
            inp = x[:, -1:] if step else x
            out = model(input_ids=inp.to(p.DEVICE), attention_mask=m.to(p.DEVICE),
                        cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.cache
            logits = out.logits[:, -1].float().cpu()
            assert t.isfinite(logits).all()
            token = logits.argmax(1)
            x, m = p.append(x, m, token)
            done |= token.eq(p.tasks.EOS)
            if done.all():
                break
        for block, seqs in zip(result, x[:, start:].chunk(copies)):
            block.extend(s[:s.index(7)+1] if 7 in s else s for s in seqs.tolist())
    return result


@t.no_grad()
def alternatives(tok, model, rows):
    """Score the entire continuation from the unmodified prompt, including stop."""
    scores, token_ids = [], []
    for i in range(0, len(rows), 4):
        part = rows[i:i+4]
        x, mask, width = inputs(tok, part)
        assert width == 0
        n = len(part[0]["candidates"])
        seqs = [tok.encode(s, add_special_tokens=False)+[p.tasks.EOS] for r in part for s in r["candidates"]]
        gold = t.tensor(seqs)
        length = gold.size(1)
        x = t.cat([x.repeat_interleave(n, 0), gold[:, :-1]], 1)
        mask = t.cat([mask.repeat_interleave(n, 0), t.ones_like(gold[:, :-1])], 1)
        out = model(input_ids=x.to(p.DEVICE), attention_mask=mask.to(p.DEVICE),
                    use_cache=False, logits_to_keep=length)
        lp = out.logits.float().cpu().log_softmax(-1).gather(-1, gold.unsqueeze(-1))
        assert t.isfinite(lp).all()
        scores.extend(lp.reshape(len(part), n, length).tolist())
        token_ids.extend(gold.reshape(len(part), n, length).tolist())
    return dict(logp=scores, ids=token_ids)


def frozen(tok, bank, panels):
    bank.cores = None
    ids = {k: greedy(tok, bank.model, rows, 1)[0] for k, rows in panels.items()}
    return dict(ids=ids, pieces=vocab(tok, [s for seqs in ids.values() for s in seqs]))


def restricted(tok, bank, panels):
    bank.cores = None
    scored = {k: alternatives(tok, bank.model, panels[k])
              for k in ("extract/full", "extract/plain", "json/full", "intent/ignore-last")}
    pieces = vocab(tok, [s for run in scored.values() for options in run["ids"] for s in options])
    return dict(scored=scored, pieces=pieces)


def dosage(tok, bank, panels, maps, seed):
    names = [f"extract.{seed}.{arm}" for arm in f.ARMS]
    trained = f.read(c.FIELDS/f"records/train-extract-{seed}.jsonl")
    assert trained["names"] == names and trained["maps"] == f.sha(c.FIELDS/"records/maps.jsonl")
    matrix = t.stack([maps[key] for key in names])
    v, logs = fit(bank, tok, f.panels()["train"]["extract"], matrix, seed)
    assert all(trained[k] == val for k, val in logs.items())
    direct, protected = v[:2]
    edits = t.stack([t.zeros_like(direct), direct*.25, direct, protected])
    set_vectors(bank, matrix[[0, 0, 0, 1]], edits)
    norms = weight_norms(bank)
    assert all(abs(a-b) < 1e-5 for a, b in zip(norms, [0., .15, .6, .6]))
    ids = {k: greedy(tok, bank.model, panels[k], 4) for k in c.DOSE}
    return dict(seed=seed, vectors=vector_hash(v), steps=f.digest(logs["steps"]), norms=norms,
                ids=ids, pieces=vocab(tok, [s for blocks in ids.values() for seqs in blocks for s in seqs]))


def run(lab, action):
    lock = c.locked()
    tok, bank, meta = prepare(lab)
    assert meta == f.read(c.FIELDS/"records/maps.jsonl")["meta"]
    panels = c.design()
    maps = reconstruct(c.FIELDS/"records") if action == "dose" else None
    previous = None
    for seed in f.SEEDS if action == "dose" else [None]:
        key = f"dose-{seed}" if seed else action
        path = lab/"records"/(key+".jsonl")
        context = dict(freeze=lock, source=f.sha(__file__), base=meta["base"])
        if path.exists():
            result = f.read(path)
            assert all(result[k] == v for k, v in context.items())
        else:
            start = perf_counter()
            if seed:
                result = dosage(tok, bank, panels, maps, seed)
            else:
                result = {"frozen": frozen, "restricted": restricted}[action](tok, bank, panels)
            save(path, dict(context, **result, seconds=perf_counter()-start))
            print(key, round(perf_counter()-start, 2), "seconds", flush=True)
        if seed:
            zero = {k: v[0] for k, v in result["ids"].items()}
            assert previous is None or previous == zero
            previous = zero
    bank.finish(meta["base"])
    print("Verified frozen parameter hashes.")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
