"""Finish the independent check by decoding every divergent prefix from scratch."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import d, p, prompt, save, t, vocab


@t.no_grad()
def finish(lab):
    d.locked()
    folder = lab/"records"
    raw = d.read(folder/"baseline.jsonl")["ids"]["greedy"]
    check = d.read(folder/"uncached.jsonl")["winners"]
    tok, _ = p.setup(lab/"lfm")
    model = p.load_model(lab/"lfm")
    before = p.frozen_signature(model)
    model.to(p.DEVICE)
    changed = {}
    for i, row in enumerate(d.evaluation(d.panels())):
        if raw[i] == check[i]:
            continue
        prefix = prompt(tok, row["prompt"])
        output = []
        for _ in range(d.CAP):
            seq = t.tensor([prefix + output], device=p.DEVICE)
            logits = model(input_ids=seq, use_cache=False, logits_to_keep=1).logits
            token = int(logits[0, -1].float().cpu().argmax())
            output.append(token)
            if token == p.tasks.EOS:
                break
        changed[str(i)] = output
        print(i, row["task"], repr(tok.decode(output)))
    assert before == p.frozen_signature(model.cpu())
    save(folder/"serial.jsonl", dict(source=d.sha(__file__), check=d.sha(folder/"uncached.jsonl"),
         ids=changed, pieces=vocab(tok, changed.values())))


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
