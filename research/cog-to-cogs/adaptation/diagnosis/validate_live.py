"""Numerical diagnostics: independent scoring and single-prompt uncached replay."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live import c, f, inputs, p, save, t, vocab


def literal(tok, row):
    text = "<|startoftext|>"
    if row["system"]:
        text += "<|im_start|>system\n" + row["system"] + "<|im_end|>\n"
    text += "<|im_start|>user\n" + row["prompt"] + "<|im_end|>\n<|im_start|>assistant\n"
    return tok.encode(text + row["prefix"], add_special_tokens=False)


def cross_entropy(model, tok, rows, record):
    """Read hidden states, apply the head and cross entropy at explicit positions."""
    largest = 0.
    for i in range(0, len(rows), 4):
        x, mask = p.inputs(tok, rows[i:i+4])
        options = t.tensor(record["ids"][i:i+4])
        copies = options.size(1)
        targets = options.flatten(0, 1)
        body = t.cat([x.repeat_interleave(copies, 0), targets[:, :-1]], 1)
        mask = t.cat([mask.repeat_interleave(copies, 0), t.ones_like(targets[:, :-1])], 1)
        hidden = model.model(input_ids=body.to(p.DEVICE), attention_mask=mask.to(p.DEVICE),
                             use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[:, x.size(1)-1:]).float().cpu()
        loss = t.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
        observed = t.tensor(record["logp"][i:i+4])
        delta = (loss.reshape_as(observed)+observed).abs().max().item()
        assert delta < 1e-5
        largest = max(largest, delta)
    return largest


def uncached(model, body, reply, width):
    """Prove prefix agreement, then decode anew from the first differing token."""
    seq = t.tensor([body+reply[width:-1]], device=p.DEVICE)
    logits = model(input_ids=seq, use_cache=False).logits[0, len(body)-1:].float().cpu()
    assert len(logits) == len(reply)-width and t.isfinite(logits).all()
    winners = logits.argmax(1).tolist()
    if winners == reply[width:]:
        return reply
    j = next(i for i,v in enumerate(winners) if v != reply[width+i])
    fresh = reply[:width]+winners[:j+1]
    while len(fresh) < f.CAP and fresh[-1] != p.tasks.EOS:
        x = t.tensor([body+fresh[width:]], device=p.DEVICE)
        step = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0,-1].float().cpu()
        assert t.isfinite(step).all()
        fresh.append(step.argmax().item())
    return fresh


@t.no_grad()
def run(lab):
    tok, _ = p.setup(lab/"lfm")
    model = p.load_model(lab/"lfm")
    before = p.frozen_signature(model)
    model.to(p.DEVICE)
    panels, folder = c.design(), lab/"records"
    frozen = f.read(folder/"frozen.jsonl")
    restricted = f.read(folder/"restricted.jsonl")
    assert c.locked() == frozen["freeze"] == restricted["freeze"]
    assert vocab(tok, [s for seqs in frozen["ids"].values() for s in seqs]) == frozen["pieces"]
    assert vocab(tok, [s for run in restricted["scored"].values()
                       for opts in run["ids"] for s in opts]) == restricted["pieces"]
    for seed in f.SEEDS:
        record = f.read(folder/f"dose-{seed}.jsonl")
        assert vocab(tok, [s for blocks in record["ids"].values()
                           for seqs in blocks for s in seqs]) == record["pieces"]
    errors = {k: cross_entropy(model, tok, panels[k], run) for k, run in restricted["scored"].items()}
    print("Maximum absolute log probability discrepancies:", errors, flush=True)
    differences = {}
    for k, rows in panels.items():
        changes = {}
        for i in range(0, len(rows), 16):
            part = rows[i:i+16]
            x, mask, width = inputs(tok, part)
            for j, row in enumerate(part):
                body = literal(tok, row)
                assert x[j, mask[j].bool()].tolist() == body
                assert mask[j].tolist() == [0]*(x.size(1)-len(body)) + [1]*len(body)
                reply = frozen["ids"][k][i+j]
                assert reply[:width] == body[len(body)-width:]
                seq = uncached(model, body, reply, width)
                if seq != reply:
                    changes[str(i+j)] = seq
        differences[k] = changes
        print(k, len(changes), "different replies", flush=True)
    assert before == p.frozen_signature(model.cpu())
    save(folder/"validation.jsonl", dict(source=f.sha(__file__), freeze=c.locked(), base=frozen["base"],
         frozen=f.sha(folder/"frozen.jsonl"), restricted=f.sha(folder/"restricted.jsonl"),
         errors=errors, differences=differences,
         pieces=vocab(tok, [s for changed in differences.values() for s in changed.values()])))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
