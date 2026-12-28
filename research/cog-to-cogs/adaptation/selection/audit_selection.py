"""Numerical check: literal ChatML, unpadded BF16, no hooks, explicit token losses."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import b, f, p, save, t


@t.no_grad()
def audit(lab):
    freeze = b.locked()
    tok, _ = p.setup(lab/"lfm")
    model = p.load_model(lab/"lfm")
    before = p.frozen_signature(model)
    assert f.digest(before) == f.read(b.MAPS/"maps.jsonl")["meta"]["base"]
    model.to(p.DEVICE)
    data = b.panels()
    scores = {}
    for name in ("train", *b.CORE):
        rows = data[name]
        scores[name] = []
        for i in range(0,len(rows),6):
            prompts, labels = [], []
            for row in rows[i:i+6]:
                literal = ("<|startoftext|><|im_start|>user\n" + row["prompt"]
                           + "<|im_end|>\n<|im_start|>assistant\n")
                body = tok.encode(literal, add_special_tokens=False)
                for value in row["candidates"]:
                    suffix = tok.encode(value+"<|im_end|>", add_special_tokens=False)
                    assert len(suffix) == 4 and suffix[-1] == 7
                    prompts.append(body + suffix[:-1])
                    labels.append(suffix)
            ids = t.tensor(prompts, device=p.DEVICE)
            features = model.model(input_ids=ids, use_cache=False).last_hidden_state
            logits = model.lm_head(features[:, -4:]).float().cpu()
            loss = t.nn.functional.cross_entropy(logits.flatten(0,1), t.tensor(labels).flatten(), reduction="none")
            assert t.isfinite(loss).all()
            scores[name].extend((-loss).reshape(6,3,4).tolist())
    assert before == p.frozen_signature(model.cpu())
    save(lab/"records/audit.jsonl", dict(freeze=freeze, source=f.sha(__file__), base=f.digest(before),
                                         scores=scores))
    print("Recalculated 2,736 complete candidate scores without padding or edit hooks.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
