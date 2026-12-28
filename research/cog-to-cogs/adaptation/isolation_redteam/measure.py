"""Frozen-model controls: prompt residuals and a bias toward smaller numeric replies."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import challenge as c
from controls import calibrate, choose, prior_changes
from rebuild import original, p, save, t
from runtime import batch
from trial import vocab


def top_four(scores, pieces, tok):
    """Resolve first-place ties like argmax, then take the next three logits."""
    first = scores.argmax(dim=1, keepdim=True)
    rest = scores.scatter(1, first, -t.inf).topk(3, dim=1).indices
    index = t.cat([first, rest], dim=1)
    values = scores.gather(1, index)
    rows = []
    for ids, logits in zip(index.tolist(), values.tolist()):
        for i in ids:
            if str(i) not in pieces:
                pieces[str(i)] = tok.decode([i], clean_up_tokenization_spaces=False)
        rows.append(list(zip(ids, logits)))
    return rows


def inputs(bank, tok, rows, pieces):
    residuals, ranks = [], []
    for i in range(0, len(rows), 8):
        ids, mask = batch(tok, rows[i:i+8], 4)
        bank.residuals = []
        scores = p.logits(bank.model, ids, mask)
        assert len(bank.residuals) == 16
        state = bank.residuals[-1].cpu()
        bank.residuals = None
        assert t.equal(scores, scores[:8].repeat(4, 1))
        assert t.equal(state, state[:8].repeat(4, 1))
        residuals.append(state[:8])
        ranks.extend(top_four(scores[:8], pieces, tok))
    return t.cat(residuals).double(), ranks


def classify(profile, hidden, test):
    norm = t.nn.functional.normalize
    mean = hidden.mean(0)
    features = norm(hidden-mean)
    sums = t.stack([features[[i for i, r in enumerate(profile) if r["family"] == k]].sum(0)
                    for k in ("sum", "bind", "copy")])
    return (norm(test-mean) @ norm(sums).T).tolist()


def greedy(bank, tok, rows, initial):
    sequences = []
    for start in range(0, len(rows), 8):
        part = rows[start:start+8]
        ids, mask = batch(tok, part, 4)
        width = ids.shape[1]
        token = t.tensor(initial[start:start+8]).repeat(4)
        finished = t.zeros(len(ids), dtype=t.bool)
        for step in range(8):
            if step:
                token = p.logits(bank.model, ids, mask).argmax(1)
            ids, mask = p.append(ids, mask, token)
            finished |= token.eq(p.tasks.EOS)
            if finished.all():
                break
        assert t.equal(ids, ids[:8].repeat(4, 1))
        sequences.extend(p.record(tok, r, seq)["ids"] for r, seq in zip(part, ids[:8, width:].tolist()))
    return sequences


@t.no_grad()
def run(lab):
    lock = c.locked()
    tok, bank, data, _, base = original(lab)
    bank.cores = None
    start = perf_counter()
    pieces = {}
    profile = data["profile"]
    hidden, _ = inputs(bank, tok, profile, pieces)
    old, winners, changed = prior_changes()
    _, calibration = inputs(bank, tok, old, pieces)
    assert winners == [row[0][0] for row in calibration]
    margin = calibrate(calibration, pieces, changed)
    rows = c.questions()
    values, ranks = inputs(bank, tok, rows, pieces)
    state = classify(profile, hidden, values)
    initial = [choose(rank, pieces, margin) if r["lexical"] else rank[0][0] for rank, r in zip(ranks, rows)]
    ids = greedy(bank, tok, rows, initial)
    pieces.update(vocab(tok, ids))
    bank.finish(base)
    save(lab / "records/probe.jsonl", dict(source=c.sha(__file__), control=c.sha(c.HERE / "controls.py"),
         lock=lock, state=state, calibration=calibration, changed=changed, margin=margin, ranks=ranks,
         ids=ids, pieces=pieces, seconds=perf_counter()-start))
    print("Measured", len(rows), "internal states and greedy controls; calibrated margin", margin)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
