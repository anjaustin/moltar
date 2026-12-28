"""Post hoc: separate starting a printed hour from selecting the correct one."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live import (c, f, fit, inputs, p, prepare, reconstruct, save, set_vectors, t,
                  vector_hash, weight_norms)


@t.no_grad()
def observe(tok, bank, rows):
    blocks = [dict(winner=[], options=[], logp=[]) for _ in c.ARMS]
    for i in range(0, len(rows), 16):
        part = rows[i:i+16]
        x, mask, width = inputs(tok, part)
        assert width == 0
        out = bank.model(input_ids=x.repeat(4, 1).to(p.DEVICE), attention_mask=mask.repeat(4, 1).to(p.DEVICE),
                         cache=None, use_cache=True, logits_to_keep=1)
        scores = out.logits[:, -1].float().cpu()
        assert t.isfinite(scores).all()
        choices = t.tensor([[tok.encode(s, add_special_tokens=False)[0] for s in r["candidates"]] for r in part])
        for r, ids in zip(part, choices.tolist()):
            assert len(set(ids)) == 5
            assert [tok.decode([v]) for v in ids] == [s[:2] for s in r["candidates"][:3]] + ["UN", "CON"]
        for block, values in zip(blocks, scores.chunk(4)):
            block["winner"].extend(values.argmax(1).tolist())
            block["options"].extend(choices.tolist())
            block["logp"].extend(values.log_softmax(1).gather(1, choices).tolist())
    return blocks


def collect(lab):
    freeze = c.locked()
    tok, bank, meta = prepare(lab)
    assert meta == f.read(c.FIELDS/"records/maps.jsonl")["meta"]
    maps = reconstruct(c.FIELDS/"records")
    panels = c.design()
    results = {}
    for seed in f.SEEDS:
        old = f.read(c.FIELDS/f"records/train-extract-{seed}.jsonl")
        matrix = t.stack([maps[name] for name in old["names"]])
        v, logs = fit(bank, tok, f.panels()["train"]["extract"], matrix, seed)
        assert all(logs[k] == old[k] for k in logs)
        edits = t.stack([t.zeros_like(v[0]), v[0]/4, v[0], v[1]])
        set_vectors(bank, matrix[[0, 0, 0, 1]], edits)
        norms = weight_norms(bank)
        assert all(abs(x-y) < 1e-5 for x,y in zip(norms, (0., .15, .6, .6)))
        results[str(seed)] = dict(vectors=vector_hash(v), norms=norms,
                                  scores={k: observe(tok, bank, panels[k]) for k in c.DOSE[:2]})
        print("Replayed", seed, flush=True)
    bank.finish(meta["base"])
    save(lab/"records/starts.jsonl", dict(freeze=freeze, source=f.sha(__file__), base=meta["base"],
                                         protocol=f.sha(c.HERE/"FIRST_TOKEN.md"), results=results))
    print("Verified frozen parameters.")


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
