"""Measure literal likelihood and the original WikiText generation criteria."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from math import fsum, log2
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import novel
from fit import RAILS, digest, load, save, scoring, topic
from observe import FREE, FORCED, SEEDS, MEM, batches, check, inputs
from record import ABSENT, parts, read

SOURCES = ("corpus", "private", "spelling", "mem")


def origin(src, depth):
    return SOURCES[src]+("_positive_depth" if depth else "_zero_depth")


def scores(out, rows, prompts, vocabulary, pairs):
    losses = {a: defaultdict(list) for a in FORCED}
    accuracy = {a: Counter() for a in FORCED}
    draws = {a: Counter() for a in FORCED[1:]}
    at_boundary = {a: [] for a in FORCED}
    by_row = []
    with ExitStack() as stack:
        files = {a: stack.enter_context((out/f"{a}-forced.bin").open("rb")) for a in FORCED}
        for i, row in enumerate(rows, 1):
            start = prompts[i][1] if i in prompts else None
            sequence = parts(row)
            seen = set()
            row_loss = {a: [] for a in FORCED}
            for pos, y in enumerate([*sequence, None]):
                labels = ["validation"]
                text = y is not None and y.strip()
                if start is not None and pos >= start:
                    labels.append("continuation")
                    if y is None:
                        labels.append("END")
                    else:
                        labels.append("earlier" if y in seen else "new")
                        x = sequence[pos-1]
                        if y not in vocabulary:
                            labels.append("unknown_target")
                            labels.append("unknown_reused" if y in seen else "unknown_new")
                        elif x not in vocabulary:
                            labels.append("unknown_input_known_target")
                        else:
                            edge = vocabulary[x], vocabulary[y]
                            labels.append("seen_pair" if edge in pairs else "unseen_pair")
                            if edge not in pairs:
                                labels.append("unseen_pair_earlier" if y in seen else "unseen_pair_new")
                guesses = {}
                for a, f in files.items():
                    step = read(f)
                    predicted = step[2]
                    p, = struct.unpack("<d", f.read(8))
                    assert 0 < p <= 1
                    bits = -log2(p)
                    for label in labels:
                        losses[a][label].append(bits)
                    if "continuation" in labels:
                        row_loss[a].append(bits)
                    if pos == start:
                        at_boundary[a].append(step)
                    if text:
                        # An OOV spelling isn't a hit under the historic ID
                        # protocol. Also measure exact literal matches.
                        c = accuracy[a]
                        scoring.score(c, vocabulary.get(predicted, len(vocabulary)), vocabulary.get(y, -1))
                        c["literal_correct"] += predicted == y
                        c["literal_correct_unknown"] += predicted == y and y not in vocabulary
                        guesses[a] = predicted == y
                if text:
                    for a, paired in draws.items():
                        paired["gains"] += guesses[a] and not guesses["corpus"]
                        paired["losses"] += guesses["corpus"] and not guesses[a]
                seen.add(y)
            if start is not None:
                by_row.append({a: fsum(row_loss[a]) for a in FORCED})
        assert all(not f.read(1) for f in files.values())
    groups = {}
    for name in losses["corpus"]:
        totals = {a: fsum(losses[a][name]) for a in FORCED}
        n = len(losses["corpus"][name])
        groups[name] = dict(units=n, bits=totals, bits_per_unit={a: v/n for a, v in totals.items()},
                            bits_saved={a: totals["corpus"]-v for a, v in totals.items()})
    paired = {}
    for a in FORCED[1:]:
        assert (draws[a]["gains"]-draws[a]["losses"] ==
                accuracy[a]["literal_correct"]-accuracy["corpus"]["literal_correct"])
        diff = [raw["corpus"]-raw[a] for raw in by_row]
        paired[a] = dict(better=sum(d > 0 for d in diff), worse=sum(d < 0 for d in diff),
                         tied=diff.count(0), rows=len(diff))
    return dict(nonblank_draw=accuracy, literal_draw_vs_corpus=draws,
                loss=groups, rows_vs_corpus=paired), at_boundary


def measure(batch, prompts, targets, body, words, vocabulary, pairs, split, expected=None):
    totals, source, status = Counter(), Counter(), Counter()
    repeats, spelling, novel, introduced = Counter(), Counter(), Counter(), Counter()
    periods = Counter()
    items = []
    examples = []
    for j, ((seq, period), (i, (q, _)), target) in enumerate(zip(
            batch, prompts.items(), targets, strict=True)):
        if expected is not None:
            assert seq[0] == expected[j], (i, seq[0], expected[j])
        s = "cycle" if period else "end"
        status[s] += 1
        if period:
            periods[period] += 1
        y = [z[2] for z in seq if z[2] is not None]
        source.update(SOURCES[src] for src, _, _ in seq)
        totals["emitted"] += len(y)
        totals["longest"] = max(totals["longest"], len(y))
        correct = bool(y) and y[0] == target[0]
        totals["correct_first"] += correct
        totals["end_with_letters"] += not period and any(c.isalpha() for t in y for c in t)
        totals["immediate_END"] += not y
        totals["exact"] += not period and y == target
        totals["exact_body"] += not period and i in body and y == target
        totals["through_five"] += len(target) >= 5 and y[:5] == target[:5]
        totals["eligible_five"] += len(target) >= 5
        totals["body_end_with_letters"] += i in body and not period and any(c.isalpha() for t in y for c in t)
        first = split[j][0]
        old_correct = first != ABSENT and words[first] == target[0]
        totals["first_gains_vs_split"] += correct and not old_correct
        totals["first_losses_vs_split"] += old_correct and not correct
        if first == ABSENT:
            totals["from_missing_END"] += not period
            totals["from_missing_with_letters"] += not period and any(c.isalpha() for t in y for c in t)
            totals["from_missing_correct_first"] += bool(y) and y[0] == target[0]
            totals["from_missing_immediate_END"] += not y
        else:
            totals["same_available_first"] += seq[0][2] == words[first]
            totals["wrong_available_first"] += words[first] != target[0]
        prompt_ids = [vocabulary.get(w, ABSENT) for w in parts(q)]
        units = [vocabulary.get(w, ABSENT) for w in y]
        item = topic.summarise(prompt_ids, units, words)
        items.append(item)
        if item:
            used = [(src, d, z) for (src, d, _), z in zip(seq, units)
                    if topic.is_word(z, words)][:topic.WORDS]
            for (_, _, previous), (src, depth, current) in zip(used, used[1:]):
                if previous == current:
                    repeats[origin(src, depth)] += 1
        unknown = unseen = 0
        seen, prompt_set = set(), set(parts(q))
        prior_pairs = set(zip(prompt_ids, prompt_ids[1:]))
        for x, w, (src, d, literal) in zip([prompt_ids[-1]]+units, units, seq):
            unknown += w == ABSENT
            if w == ABSENT:
                previous = "prompt" if literal in prompt_set else "earlier_output" if literal in seen else "new"
                spelling[SOURCES[src]+"_"+previous] += 1
                seen.add(literal)
            if ABSENT not in (x, w):
                totals["known_pairs"] += 1
                if (x, w) not in pairs:
                    unseen += 1
                    novel[origin(src, d)] += 1
                    if (x, w) not in prior_pairs:
                        introduced[origin(src, d)] += 1
                    # A matching private suffix must have supplied a
                    # pair already present here. A corpus match cannot
                    # supply a pair absent from training.
                    assert not d or (src == 1 and (x, w) in prior_pairs)
                prior_pairs.add((x, w))
        totals["new_spelling_units"] += unknown
        totals["responses_with_new_spelling"] += unknown > 0
        totals["unseen_known_pairs"] += unseen
        totals["responses_with_unseen_known_pair"] += unseen > 0
        if not j:
            examples.append(dict(row=i, prompt=q.decode(), status=s, period=period,
                                 target_start=target[:5], first_choices=[
                                     dict(source=SOURCES[src], depth=d, unit=w) for src, d, w in seq[:5]],
                                 response="".join(" "+w for w in y)))
    assert sum(repeats.values()) == sum(x["repeats"] for x in items if x)
    assert sum(spelling.values()) == totals["new_spelling_units"]
    assert sum(novel.values()) == totals["unseen_known_pairs"]
    return dict(status=status, **totals, source=source, periods=periods,
                immediate_repeats_by_source=repeats, outside_vocabulary=spelling,
                unseen_by_source=novel, first_in_sequence_by_source=introduced,
                topic=topic.totals([x for x in items if x]), first_prompt=examples[0]), items


def read_split(rails, words, prompts):
    first, items = [], []
    with (rails/MEM/"split.bin").open("rb") as f:
        for q in prompts:
            status, _, units = scoring.free_response(f)
            first.append((units[0] if units else 0 if status == "end" else ABSENT, units))
            items.append(topic.summarise(q, units, words))
        assert not f.read(1)
    return first, items


def collect(dataset, tape, doc, rails, base, out, receipt, result):
    recorded = check(base, out)
    assert inputs(tape, doc, rails, base) == recorded["inputs"]
    audit = load(receipt)
    assert audit["reader"] == digest(HERE/"replay.py")
    assert audit["recordings"] == digest(out/"recordings.json")
    with TemporaryDirectory(dir=base) as tmp:
        rows, prompts, _, _ = scoring.prepare(dataset, tape, Path(tmp), b" ")
        for n in ("forced.bin", "free.bin"):
            assert digest(Path(tmp)/n) == digest(out/n)
    words = load(tape/"vocab.json")
    vocab = {s: i for i, s in enumerate(words)}
    pairs = {(a, b) for row in topic.rows(tape/"train.bin") for a, b in zip(row, row[1:])}
    targets = [parts(rows[i-1])[n:] for i, (_, n) in prompts.items()]
    for (i, (q, _)), target in zip(prompts.items(), targets, strict=True):
        assert q+b" "+b" ".join(x.encode() for x in target) == rows[i-1]
    body = {i for i, (q, _) in prompts.items() if not q.lstrip().startswith(b"=")}
    prior = load(RAILS/"results.json")
    control = prior["arms"][MEM]["modes"]["split"]
    qids = list(topic.rows(out/"free.bin"))
    split, reference = read_split(rails, words, qids)
    assert topic.totals([x for x in reference if x]) == control["topic"]
    truth = [topic.summarise(q, [vocab.get(w, ABSENT) for w in y], words)
             for q, y in zip(qids, targets, strict=True)]
    assert topic.totals([x for x in truth if x]) == prior["real_topic"]
    forced, starts = scores(out, rows, prompts, vocab, pairs)
    results = {}
    for seed in SEEDS:
        items = {"split": reference}
        results[seed] = {}
        for arm in FREE:
            sample, items[arm] = measure(batches(out/f"{arm}-{seed}.bin"), prompts, targets, body, words,
                                         vocab, pairs, split, starts.get(arm) if seed == SEEDS[0] else None)
            if arm.endswith("handoff"):
                assert sample["same_available_first"] == control["status"]["end"]
            assert (sample["first_gains_vs_split"]-sample["first_losses_vs_split"] ==
                    sample["correct_first"]-control["correct_first"])
            sample["vs_split"] = topic.paired(items, arm, "split")
            if arm != "corpus":
                sample["vs_corpus"] = topic.paired(items, arm, "corpus")
            assert sum(sample["source"].values()) == audit["decisions"][arm][seed-1]
            results[seed][arm] = sample
    assert all(m["total"] == prior["arms"][MEM]["observed"]["total"]
               for m in forced["nonblank_draw"].values())
    trace = novel.trace(tape, base, out, rows, prompts, pairs)
    assert all(sum(group["positions"] for group in groups) == forced["loss"]["unseen_pair_new"]["units"]
               for groups in trace["gates"].values())
    record = dict(reader=digest(Path(__file__)), recordings=digest(out/"recordings.json"),
                  novel_reader=digest(HERE/"novel.py"), unseen_pair_new_trace=trace,
                  inputs=recorded["inputs"], training=load(base/"run/sealed.json"),
                  correction=load(base/"one/sealed.json"), replay=digest(receipt), audit=audit,
                  rows=len(rows), prompts=len(prompts), body=len(body), real=prior["real_topic"],
                  prompts_with_unknown_target=sum(any(x not in vocab for x in y) for y in targets),
                  observed=prior["arms"][MEM]["observed"], split=control, forced=forced, free=results)
    save(result, record)
    print("Saved", result, digest(result))
    print("Bits per continuation unit:", forced["loss"]["continuation"]["bits_per_unit"])
    print("Seed 1:", {a: (s["status"], s["topic"]) for a, s in results[1].items()})


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 9:
        sys.exit("python -IB report.py DATASET TAPE DOCUMENT_ROOT RAILS BASE EVAL REPLAY NEW_RESULTS")
    collect(*map(Path, sys.argv[1:]))
