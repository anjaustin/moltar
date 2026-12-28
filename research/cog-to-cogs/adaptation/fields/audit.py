"""Post-run diagnostics only. Check greedy prefixes without hooks, padding or caches."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn import d, p, save, t
from trial import vocab


def prompt(tok, text):
    ids = tok.apply_chat_template([dict(role="user", content=text)], add_generation_prompt=True,
                                  tokenize=True, return_dict=False)
    assert tok.decode(ids, skip_special_tokens=False) == (
        "<|startoftext|><|im_start|>user\n"+text+"<|im_end|>\n<|im_start|>assistant\n")
    return ids


@t.no_grad()
def uncached(lab):
    lock = d.locked()
    tok, _ = p.setup(lab/"lfm")
    folder = lab/"records"
    base = d.read(folder/"baseline.jsonl")
    assert base["freeze"] == lock
    model = p.load_model(lab/"lfm")
    before = p.frozen_signature(model)
    model.to(p.DEVICE)
    rows = d.evaluation(d.panels())
    check = []
    start = perf_counter()
    for r, ids in zip(rows, base["ids"]["greedy"]):
        # If every next-token winner is identical, induction gives the entire
        # greedy reply. After the first difference this is a prefix check only.
        body = prompt(tok, r["prompt"])
        seq = t.tensor([body + ids[:-1]], device=p.DEVICE)
        out = model(input_ids=seq, use_cache=False).logits[0, len(body)-1:].float().cpu()
        assert len(out) == len(ids) and t.isfinite(out).all()
        check.append(out.argmax(1).tolist())
    assert before == p.frozen_signature(model.cpu())
    match = [a == b for a, b in zip(check, base["ids"]["greedy"])]
    print("Uncached greedy prefixes:", sum(match), "/", len(rows), "entire replies agree")
    save(folder/"uncached.jsonl", dict(source=d.sha(__file__), baseline=d.sha(folder/"baseline.jsonl"),
         winners=check, seconds=perf_counter()-start))


def tokens(lab):
    d.locked()
    tok, _ = p.setup(lab/"lfm")
    folder = lab/"records"
    phone = d.read(folder/"handset.jsonl")
    rows = d.evaluation(d.panels())
    phone_ids = [prompt(tok, row["prompt"]) for row in rows]
    assert phone_ids == [x["prompt"] for x in phone["rows"]]
    for item in phone["rows"]:
        for i, piece in item["tokens"]:
            assert tok.decode([i], clean_up_tokenization_spaces=False) == bytes.fromhex(piece).decode()
    print("Handset inputs and response pieces match the pinned tokenizer.")
    files = [folder/"baseline.jsonl"] + sorted(folder.glob("eval-*.jsonl"))
    assert len(files) == 16
    total = 0
    for file in files:
        run = d.read(file)
        if file == files[0]:
            sets, extra = [run["ids"]], list(run["profiles"].values())
        else:
            sets, extra = run["ids"], [run["calibration"]]
        ids = [x for block in sets for seqs in block.values() for x in seqs]
        ids.extend(x for seqs in extra for x in seqs)
        assert run["pieces"] == vocab(tok, ids)
        total += len(ids)
    print("Verified", total, "BF16 sequences with the pinned tokenizer.")


if __name__ == "__main__":
    {"uncached": uncached, "tokens": tokens}[sys.argv[2]](Path(sys.argv[1]))
