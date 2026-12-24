"""A separate arithmetic readout from the checkpoint's raw masks."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import digest, line, lock, save, start
from reader import MODEL, connect, corpus, policy, rows, vocab

ARMS = ("frequency", "direct", "speaker", "order_direct", "order")


class Tables:
    def __init__(self):
        with connect() as db:
            self.words = vocab(db)
            self.id = {w:i for i, w in enumerate(self.words)}
            self.best, self.edges, self.votes = {}, {}, {}
            for k, y, counts, direct, indirect in rows(db):
                self.best[k] = y
                self.edges[k] = dict(counts)
                assert y in self.edges[k]
                if direct or indirect:
                    seen = 0
                    for mask in (*direct.values(), *indirect.values()):
                        assert mask and not (mask & seen)
                        seen |= mask
                    # The current unit cannot predict its own continuation
                    # here: it was present for every alternative at its row.
                    assert not ((seen >> k) & 1) and not (seen & 1)
                    assert (direct.keys() | indirect.keys()) <= self.edges[k].keys()
                    self.votes[k] = (seen, direct, indirect)
        assert set(self.votes) == policy()
        assert set(self.best) == set(range(len(self.words)))
        assert json.loads((MODEL/"trained.json").read_bytes())["separator"] == "20"

    def signals(self, history, active):
        """Return every distinct triggered target with its supporting cue mask."""
        k = history[-1] if history else 0
        if k not in self.votes:
            return {}, {}
        seen, d, t = self.votes[k]
        if not seen & active:
            return {}, {}
        return tuple({y:m & active for y, m in bank.items() if m & active} for bank in (d, t))


def route(history, bank, fallback):
    if not bank:
        return fallback, fallback
    if len(bank) == 1:
        y = next(iter(bank))
        return y, y
    def find(xs):
        for x in xs:
            if x > 0:
                for y, mask in bank.items():
                    if (mask >> x) & 1:
                        return y
        raise AssertionError("Mask without an active cue")
    return find(history), find(reversed(history))


def combine(d, t):
    all_votes = d.copy()
    for y, mask in t.items():
        all_votes[y] = all_votes.get(y, 0) | mask
    return all_votes


def decisions(tables, history, active):
    k = history[-1] if history else 0
    win = tables.best.get(k, -1)
    d, t = tables.signals(history, active)
    mixed = combine(d, t)
    a, b = route(history, mixed, win)
    x, y = route(history, d, win)
    def unanimous(votes):
        return -2 if len(votes) > 1 else next(iter(votes), win)
    pred = (win, unanimous(d), unanimous(d or t), x if x == y else -2, a if a == b else -2)
    # Reverse only the order of the past. Keep the row and the set of cues
    # unchanged. Check by another scan, without presenting a new example.
    if history:
        rev = history[-2::-1]+[k] if len(history) > 1 else [k]
        assert route(rev, mixed, win) == (b, a)
    return pred, (a, b), d, t, mixed


def outcome(actual, pred):
    return actual >= 0 and actual == pred


def compare(tables, out):
    train = set(corpus("train"))
    val = corpus("validation")
    pairwise = defaultdict(Counter)
    breakdown = defaultdict(Counter)
    tally = defaultdict(Counter)
    route_counts = defaultdict(Counter)
    bound = defaultdict(Counter)
    collisions = Counter()
    duplicates = Counter()
    examples = {}
    tokens = Counter()
    with (out/"forced.jsonl").open("xb") as f, (out/"alternatives.jsonl").open("xb") as alt:
        for row, record in enumerate(val, 1):
            history, outputs, cases = [], [], []
            active = 0
            duplicate = record in train
            duplicates["rows"] += 1
            duplicates["nonempty"] += bool(record)
            duplicates["duplicate"] += duplicate
            duplicates["nonempty_duplicate"] += bool(record) and duplicate
            parts = record.split(b" ") if record else []
            for w in (*parts, None):
                k = history[-1] if history else 0
                target = tables.id.get(w, -1)
                pred, (a, b), d, t, mix = decisions(tables, history, active)
                base, direct, speaker, local, actual = pred
                outputs.append(actual)
                cases.append((target, *pred, a, b))
                kind = "end" if w is None else "text" if w.strip() else "whitespace_or_empty"
                hit = outcome(target, actual)
                baseline_hit = outcome(target, base)
                for label in ("all", kind):
                    tally[label].update(total=1, correct=int(hit), missing=int(actual == -1),
                                        conflict=int(actual == -2), unseen_target=int(target == -1),
                                        wrong=int(actual >= 0 and not hit))
                if kind == "text":
                    reach = ("unknown_target" if target < 0 else "unknown_context" if k < 0
                             else "absent_edge" if target not in tables.edges[k] else "available")
                    assert not hit or reach == "available"
                    src = ("missing" if k < 0 else "fallback" if not mix else
                           "mixed" if d and t else "direct" if d else "transfer")
                    for name, p in zip(ARMS, pred):
                        ok = outcome(target, p)
                        pairwise[name].update(correct=int(ok), wrong=int(p >= 0 and not ok),
                                              missing=int(p == -1), conflicts=int(p == -2),
                                              gains=int(ok and not baseline_hit),
                                              losses=int(baseline_hit and not ok),
                                              changed=int(base != p), total=1)
                        pairwise[name].update(order_gains=int(hit and not ok),
                                              order_losses=int(ok and not hit),
                                              order_changes=int(actual != p))
                    groups = [reach, "seen_record" if duplicate else "new_record",
                              "heading" if record.lstrip().startswith(b"=") else "body",
                              "alphabetic" if any(c.isalpha() for c in w.decode()) else "no_letters"]
                    if not duplicate and groups[2] == "body" and groups[3] == "alphabetic":
                        groups.append("new_body_with_letters")
                    for label in groups:
                        breakdown[label].update(total=1, correct=int(hit), frequency=int(baseline_hit))
                    route_counts[src].update(total=1, correct=int(hit), conflicts=int(actual == -2),
                                             gains=int(hit and not baseline_hit), losses=int(baseline_hit and not hit))
                    if hit:
                        tokens[w.decode()] += 1
                    flags = dict(eligible=bool(mix), different=a != b,
                                 spread=len(mix) > 1, silent_middle=len(mix) > 1 and a == b,
                                 first_only=a != b and outcome(target, a),
                                 last_only=a != b and outcome(target, b),
                                 middle_only=target in mix and target not in (a, b),
                                 direct_hit=target in d, transfer_hit=target in t,
                                 either_endpoint=outcome(target, a) or outcome(target, b),
                                 endpoint_or_best=baseline_hit or outcome(target, a) or outcome(target, b),
                                 any_vote_or_best=baseline_hit or target in mix)
                    for name, yes in flags.items():
                        if yes:
                            collisions[name] += 1
                            collisions[name+"_hits"] += hit
                    bound[k].update(first=int(outcome(target, a)), last=int(outcome(target, b)),
                                    frequency=int(baseline_hit))
                    for label, applies in (("gain", hit and not baseline_hit),
                                           ("loss", baseline_hit and not hit and actual >= 0),
                                           ("conflict_loss", baseline_hit and actual == -2),
                                           ("ignored_middle", flags["silent_middle"] and flags["middle_only"])):
                        if applies and label not in examples:
                            def show(v):
                                return tables.words[v].decode() if v > 0 else {0:"<END>", -1:"<missing>", -2:"<conflict>"}[v]
                            examples[label] = dict(row=row, position=len(history),
                                prefix=b" ".join(parts[max(0, len(history)-7):len(history)]).decode(),
                                expected=w.decode(), frequency=show(base), observed=show(actual),
                                first=show(a), last=show(b), source=src)
                if w is not None:
                    history.append(target)
                    if target > 0:
                        active |= 1 << target
            f.write(line([row, outputs]))
            alt.write(line([row, cases]))
    original = json.loads((MODEL/"validation.json").read_bytes())
    assert tally == original["next_unit"]
    oracle = dict(always_first=sum(x["first"] for x in bound.values()),
                  always_last=sum(x["last"] for x in bound.values()),
                  per_row_first_or_last=sum(max(x["first"], x["last"]) for x in bound.values()),
                  per_row_including_frequency=sum(max(x.values()) for x in bound.values()))
    return dict(original=tally, paired=pairwise, route=route_counts, text=breakdown,
                reversal_checked=tally["all"]["total"]-len(val), overlap=duplicates, bounds=oracle,
                conflicts=collisions, examples=examples, most_common_hits=tokens.most_common(12),
                recordings={n:digest(out/n) for n in ("forced.jsonl", "alternatives.jsonl")})


if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = ("reader.py", "decisions.py")
    frozen = start(out, names)
    begin = perf_counter_ns()
    result = compare(Tables(), out)
    assert frozen == lock(names)
    save(out/"summary.json", result)
    save(out/"elapsed.json", dict(elapsed_ns=perf_counter_ns()-begin))
    print(result)
