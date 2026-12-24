"""Post-analysis cross-check of all five readouts with the packaged switch code."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from time import perf_counter_ns
from unicodedata import category

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import BASE, HERE, digest, line, lock, save, start


def kind(w):
    if w is None:
        return "end"
    if not w.strip():
        return "whitespace"
    text = w.decode()
    if any(c.isalpha() for c in text):
        return "letters"
    if any(c.isnumeric() for c in text):
        return "numbers_without_letters"
    if all(category(c).startswith("P") for c in text):
        return "punctuation"
    return "remaining_symbols"


def run(out):
    sys.path.insert(0, str(HERE.parent))
    from bank import pack_masks
    from data import records
    from predict import predict, restore
    from train_order import Routes, TrainingOrder

    order, _ = restore(BASE/"full")
    model = order.model
    # Separate working latches: replay Order with the direct mask alone.
    local = TrainingOrder(model)
    local.policy = order.policy.copy()
    blank = pack_masks({})
    for k, direct in model.db.execute("select id,direct from rows"):
        if k in local.by_key:
            local.by_key[k] = Routes(direct, blank, model.offset)
    best = dict(model.db.execute("select id,best from rows"))
    groups = defaultdict(Counter)
    totals, by_record, loss, boundary = Counter(), Counter(), Counter(), Counter()
    newline = model.address[b"\n"]
    def disconnected(_):
        raise AssertionError("Unexpected sensor")
    with (out/"replay.jsonl").open("xb") as f:
        for row, raw in enumerate(records(BASE/"dataset", "validation"), 1):
            order.reset()
            local.reset()
            k = active = delta = 0
            choices = []
            for w in (*model.codec.split(raw)[0], None):
                y = model.address.get(w, -1) if w is not None else 0
                state = k, active, 0, 0
                mode = [model.choose(state, name, disconnected)[0] for name in ("last", "direct", "transfer")]
                direct = predict(local, best)
                observed = predict(order, best)
                choices.append((y, *mode, direct, observed))
                hit = observed >= 0 and observed == y
                first = mode[0] >= 0 and mode[0] == y
                totals.update(transitions=1, correct=int(hit))
                groups[kind(w)].update(total=1, correct=int(hit), frequency=int(first))
                if w and w.strip():
                    delta += int(hit)-int(first)
                    if first and not hit:
                        loss["conflict" if observed == -2 else "missing" if observed < 0 else "wrong"] += 1
                if y == 0:
                    boundary["end_after_supplied_newline" if k == newline else "end_other"] += 1
                    boundary["correct_end_after_supplied_newline" if k == newline else "correct_end_other"] += hit
                boundary["newline_target"] += y == newline
                boundary["newline_prediction"] += observed == newline
                boundary["correct_newline"] += observed == y == newline
                if w is not None:
                    k = y
                    if y > 0:
                        active = model.g.merge(active, 1 << y)
                    order.advance(y)
                    local.advance(y)
            if raw:
                by_record["order_more" if delta > 0 else "frequency_more" if delta < 0 else "tied"] += 1
            f.write(line([row, choices]))
    model.close()
    return dict(totals=totals, groups=groups, losses=loss, boundaries=boundary,
                nonempty_record_text_hits=by_record, gates=model.g.calls,
                recordings={"replay.jsonl":digest(out/"replay.jsonl")})


if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = ("replay.py",)
    frozen = start(out, names)
    begin = perf_counter_ns()
    result = run(out)
    assert frozen == lock(names)
    save(out/"summary.json", result)
    save(out/"elapsed.json", dict(elapsed_ns=perf_counter_ns()-begin))
    print(result)
