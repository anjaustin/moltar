"""Collect the predeclared comparisons on the original recorded prefixes."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from math import fsum, isclose, log2
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import (ARMS, GEN, SEEDS, Index, digest, load, prob, read, recordings,
                    save, scoring, tape)
from run import HERE, sources
from record import ABSENT, parts
from observe import batches
from report import measure, read_split, topic


def occurrences(b, words):
    """Recover the motivating example from literal rows and from the integer tape."""
    keys = ("Michigan", "Department", "Transportation")
    cue, second, third = map(words.index, keys)
    joins = Counter()
    branches = {}
    first, other, joint = set(), set(), Counter()
    raw = scoring.records(b/"wikitext2/dataset", "train")
    for i, (text, row) in enumerate(zip(raw, topic.rows(tape(b)/"train.bin"), strict=True), 1):
        literals = parts(text)
        assert literals == [words[u] for u in row]
        if keys[0] in literals:
            tail = literals[literals.index(keys[0])+1:]
            joins[(keys[1] in tail, keys[2] in tail)] += 1
            if keys[1] in tail:
                suffix = tail[tail.index(keys[1])+1:]
                branches[i] = dict(next=suffix[0] if suffix else None,
                                   distance=suffix.index(keys[2])+1 if keys[2] in suffix else None)
        if cue not in row and second not in row:
            continue
        recent = {}
        for y in row:
            if topic.is_word(y, words):
                if cue in recent:
                    first.add(y)
                if second in recent:
                    other.add(y)
                if cue in recent and second in recent:
                    joint[y] += 1
            recent.pop(y, None)
            recent[y] = None
            if len(recent) > 16:
                del recent[next(iter(recent))]
    assert joint.keys() <= first & other
    return dict(keys=keys, rows=sum(joins.values()), second_only=joins[True, False],
                third_only=joins[False, True], both=joins[True, True], neither=joins[False, False],
                after_second=branches, with_first=len(first), with_second=len(other),
                intersection=len(first & other), simultaneous=len(joint), third_hits=joint[third])


def describe(db, seen, whole, x, y, entry):
    peak, row, size, mass, _, _, a, b, c, d, _ = entry
    members = set() if not peak else set(db.rows[row]) - db.common - seen - db.succ[x]
    assert len(members) == size and sum(db.frequency[u] for u in members) == mass
    n = db.remaining[x] - sum(db.frequency[u] for u in seen-db.succ[x] if isinstance(u, int))
    assert n >= mass
    active = bool(a+b and c+d and n > mass)
    future = not whole.isdisjoint(members)
    return dict(training_row=row+1 if peak else None, peak=peak, size=size, mass=mass,
                total=n, active=active, future=future, now=y in members, prior_share=mass/n,
                forecast=prob(a, b) if active else None,
                next_share=prob(a, b)*prob(c, d) if active else None)


def calibration(items):
    active = [v for v in items if v["active"]]
    def brier(key, outcome):
        return fsum((v[key]-v[outcome])**2 for v in active)/len(active)
    return dict(positions=len(items), nonempty=sum(bool(v["size"]) for v in items),
                active=len(active), future=sum(v["future"] for v in active),
                now=sum(v["now"] for v in active),
                sum_forecast=fsum(v["forecast"] for v in active),
                sum_next_share=fsum(v["next_share"] for v in active),
                future_brier=brier("forecast", "future"),
                now_brier=brier("next_share", "now"), prior_brier=brier("prior_share", "now"))


def compare(logs, a, b):
    groups = defaultdict(list)
    for row, pa, pb in zip(logs["rows"], logs[a], logs[b], strict=True):
        groups[row].append(log2(pa/pb))
    gains = [fsum(v) for v in groups.values()]
    return dict(bits_saved=fsum(gains), positions_better=sum(x > y for x, y in zip(logs[a], logs[b])),
                positions_worse=sum(x < y for x, y in zip(logs[a], logs[b])),
                rows_better=sum(d > 0 for d in gains), rows_worse=sum(d < 0 for d in gains),
                rows_tied=gains.count(0))


def forced(run, rows, cuts, words, gold, db):
    ids = {w: i for i, w in enumerate(words)}
    names = ("off", *ARMS)
    groups = {k: defaultdict(list) for k in ("continuation", "unseen_pair_new", "other")}
    states = {k: [] for k in ARMS}
    examples, counters, hit = {}, Counter(), Counter()
    paired = {a: Counter() for a in ARMS}
    partitions, coverage, types = (defaultdict(list) for _ in range(3))
    ev = run/"eval"
    with ExitStack() as stack:
        streams = {a: stack.enter_context((ev/f"{a}-forced.bin").open("rb")) for a in names}
        meta = {a: struct.iter_unpack("<11I", (ev/f"{a}-forced.trace").read_bytes()) for a in ARMS}
        for i, raw in enumerate(rows, 1):
            start = cuts.get(i)
            text = parts(raw)
            units = [ids.get(w, w) for w in text]
            whole, seen, x = set(units), set(), 0
            for j, y in enumerate([*units, 0]):
                ps, samples = {}, {}
                entries = {a: next(f) for a, f in meta.items()}
                for a, f in streams.items():
                    samples[a] = read(f)
                    ps[a], = struct.unpack("<d", f.read(8))
                if y and text[j].strip():
                    right = {a: sample[2] == text[j] for a, sample in samples.items()}
                    hit.update(right)
                    for a in ARMS:
                        paired[a]["gains"] += right[a] and not right["off"]
                        paired[a]["losses"] += right["off"] and not right[a]
                if start and j == start:
                    assert entries["growing"] == entries["fixed"]
                    assert ps["growing"] == ps["fixed"] and samples["growing"] == samples["fixed"]
                    counters["identical_prompt_forecasts"] += 1
                affected = (y and y not in seen and x and isinstance(x, int) and
                            isinstance(y, int) and y not in db.succ[x])
                if not affected:
                    assert len(set(ps.values())) == 1
                if start and j >= start:
                    for name in ("continuation", "unseen_pair_new" if affected else "other"):
                        groups[name]["rows"].append(i)
                        for a in names:
                            groups[name][a].append(ps[a])
                    if affected:
                        observed = {a: describe(db, seen, whole, x, y, entries[a]) for a in ARMS}
                        for a, value in observed.items():
                            states[a].append(value)
                        f, g = observed["fixed"], observed["growing"]
                        counters["different_winner"] += g["training_row"] != f["training_row"]
                        counters["different_peak"] += g["peak"] != f["peak"]
                        counters["both_active"] += g["active"] and f["active"]
                        counters["gained_membership"] += g["now"] and not f["now"]
                        counters["lost_membership"] += f["now"] and not g["now"]
                        label = ("fixed" if f["now"] else "outside")+"_"+("growing" if g["now"] else "outside")
                        gain = log2(ps["growing"]/ps["fixed"])
                        partitions[label].append(gain)
                        enabled = ("neither", "fixed_only", "growing_only", "both")[2*g["active"]+f["active"]]
                        coverage[enabled].append(gain)
                        types["letters" if topic.is_word(y, words) else "other"].append(gain)
                        key = "gain" if g["now"] else "loss"
                        if g["now"] != f["now"] and key not in examples:
                            examples[key] = dict(row=i, prior_units=j, prompt=" ".join(text[:start]),
                                                 last_units=" ".join(text[max(0, j-8):j]),
                                                 reference=words[y], probabilities=ps, **observed)
                seen.add(y)
                x = y
        assert all(not f.read(1) for f in streams.values())
        assert all(next(f, None) is None for f in meta.values())
    losses = {}
    for name, logs in groups.items():
        n = len(logs["rows"])
        bits = {a: fsum(-log2(p) for p in logs[a]) for a in names}
        if name != "other":
            old = gold["forced"]["loss"][name]
            assert n == old["units"] and isclose(bits["off"], old["bits"]["single"], rel_tol=1e-13)
        losses[name] = dict(units=n, bits=bits, bits_per_unit={a: v/n for a, v in bits.items()},
                            growing_vs_fixed=compare(logs, "growing", "fixed"),
                            growing_vs_off=compare(logs, "growing", "off"),
                            fixed_vs_off=compare(logs, "fixed", "off"))
    assert hit["off"] == gold["forced"]["nonblank_draw"]["single"]["literal_correct"]
    for a, counts in paired.items():
        assert counts["gains"]-counts["losses"] == hit[a]-hit["off"]
    common = [f["active"] and g["active"] for f, g in zip(*states.values(), strict=True)]

    def attribution(values):
        assert sum(map(len, values.values())) == losses["unseen_pair_new"]["units"]
        return {k: dict(positions=len(v), bits_saved_vs_fixed=fsum(v)) for k, v in values.items()}

    return dict(loss=losses, conditional={a: calibration(v) for a, v in states.items()},
                common={a: calibration([v for ok, v in zip(common, values, strict=True) if ok])
                        for a, values in states.items()},
                membership=attribution(partitions), coverage=attribution(coverage), units=attribution(types),
                examples=examples, changes=counters, literal_nonblank_hits=hit, literal_vs_off=paired)


def feedback(path, qids, ids, words, db):
    """Post-run diagnostic: follow private votes after sampling, without any reference text."""
    logs = struct.iter_unpack("<11I", path.with_suffix(".trace").read_bytes())
    totals = Counter()
    example = None
    for i, (q, (steps, period)) in enumerate(zip(qids, batches(path), strict=True)):
        assert not period
        prompt = set(q)-db.common-{ABSENT}
        p = next(logs)
        opening = p[1]
        totals["initial_winner"] += opening != ABSENT
        displaced = lost = False
        seen, x = set(q), q[-1]
        for j, (src, depth, w) in enumerate(steps[:-1], 1):
            nxt = next(logs)
            u = ids.get(w, ABSENT)
            switched = nxt[1] != p[1]
            totals["switches"] += switched
            displaced |= nxt[1] != opening
            assert nxt[0] >= p[0]
            if switched and nxt[1] != ABSENT and prompt.isdisjoint(db.rows[nxt[1]]):
                lost = True
            if src == depth == 0 and p[-1] != u:
                assert u != ABSENT and p[0] and p[2]
                if u in db.rows[p[1]] and db.weight(u):
                    # A vote for the current winner also helps each rival
                    # containing the unit by exactly the same amount.
                    assert not switched and nxt[0] == p[0]+db.weight(u)
                    totals["redirected_in"] += 1
                    if i == 0 and example is None:
                        members = set(db.rows[p[1]])-db.common-seen-db.succ[x]
                        assert u in members and sum(db.frequency[y] for y in members) == p[3]
                        ranked = sorted(members, key=lambda y: (-db.frequency[y], y))
                        example = dict(position=j, before=words[p[-1]], after=w, training_row=p[1]+1,
                                       peak_before=p[0], peak_after=nxt[0], set_mass=p[3], set_size=p[2],
                                       ticket_counts={words[y]: db.frequency[y] for y in ranked})
                else:
                    totals["redirected_out"] += 1
                    totals["switches_on_exit"] += switched
            p, x = nxt, u
            seen.add(u)
        totals["responses_changed_winner"] += displaced
        totals["responses_reached_disjoint_winner"] += lost
        totals["ended_with_different_winner"] += p[1] != opening
        totals["ended_with_disjoint_winner"] += p[1] != ABSENT and prompt.isdisjoint(db.rows[p[1]])
    assert next(logs, None) is None
    return dict(**totals, first_prompt_redirect_in=example)


def free(b, run, rows, prompts, words, gold, db):
    ids = {w: i for i, w in enumerate(words)}
    pairs = {(x, y) for x, targets in enumerate(db.succ) for y in targets if x}
    qids = [[ids.get(w, ABSENT) for w in parts(q)] for q, _ in prompts.values()]
    split, _ = read_split(b/"wikitext2-rails", words, qids)
    targets = [parts(rows[i-1])[j:] for i, (_, j) in prompts.items()]
    body = {i for i, (q, _) in prompts.items() if not q.lstrip().startswith(b"=")}
    assert len(body) == gold["body"] and len(prompts) == gold["prompts"]
    results = {}
    for seed in SEEDS:
        results[seed] = {}
        for suffix in ("", "-handoff"):
            prior = None
            for arm in ("off", *ARMS):
                name = arm+suffix
                path = run/"eval"/f"{name}-{seed}.bin"
                data, items = measure(batches(path), prompts, targets, body, words, ids, pairs, split)
                assert data["status"] == {"end": len(prompts)}
                if suffix:
                    assert data["same_available_first"] == gold["free"][str(seed)]["single-handoff"]["same_available_first"]
                if arm == "off":
                    before = gold["free"][str(seed)]["single"+suffix]
                    assert all(before[k] == v for k, v in data.items())
                    prior = items
                else:
                    data["vs_off"] = topic.paired({"new": items, "old": prior}, "new", "old")
                    if arm == "fixed":
                        fixed = items
                    else:
                        data["topic_vs_fixed"] = topic.paired({"new": items, "fixed": fixed}, "new", "fixed")
                        data["feedback"] = feedback(path, qids, ids, words, db)
                results[seed][name] = data
            files = [run/"eval"/f"{a}{suffix}-{seed}.bin" for a in ARMS]
            same = different = 0
            for (first, _), (second, _) in zip(*map(batches, files), strict=True):
                assert first[0] == second[0]
                a, c = [w for _, _, w in first], [w for _, _, w in second]
                same += a == c
                different += a != c
            results[seed]["growing"+suffix]["vs_fixed"] = dict(same=same, different=different)
    return results


def main(b, run, output):
    seal = recordings(b, run)
    gold = load(GEN/"results.json")
    training, validation = [load(run/f"{name}.json") for name in ("training", "inference")]
    for audit in (training, validation):
        assert digest(HERE/"verify.py") == audit["reader"] and audit["model"] == digest(run/"sealed.json")
    assert validation["recordings"] == seal
    words = load(tape(b)/"vocab.json")
    db = Index(len(words))
    db.restore(run/"sets.bin")
    rows = scoring.records(b/"wikitext2/dataset", "validation")
    prompts = {}
    for i, raw in enumerate(rows, 1):
        spans = list(re.finditer(rb"\S+", raw))
        if len(spans) > 8:
            q = raw[:spans[7].end()]
            prompts[i] = q, len(parts(q))
    scores = forced(run, rows, {i: j for i, (_, j) in prompts.items()}, words, gold, db)
    samples = free(b, run, rows, prompts, words, gold, db)
    data = dict(training=load(run/"sealed.json"), checkpoint_bytes=(run/"sets.bin").stat().st_size,
                motivating_example=occurrences(b, words),
                manifests=load(run/"eval/recordings.json"), training_replay=training,
                inference_replay=validation, forced=scores, free=samples,
                sources=sources([HERE/n for n in ("verify.py", "measure.py", "generate.py")]
                                + [GEN/n for n in ("report.py", "replay.py", "observe.py")]))
    save(output, data)
    print(output, digest(output))
    for name, group in scores["loss"].items():
        print(name, group["units"], group["bits_per_unit"])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB measure.py BUILD_ROOT RUN NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
