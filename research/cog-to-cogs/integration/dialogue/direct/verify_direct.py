"""Bind both runs to their tapes and measure what the two answer paths could express."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import timing
from attention import checkpoint
from learn_direct import ABSENT, ARMS, HERE, build, digest, files, load, save, sealed
from reproduce_direct import corrected
from score_direct import (Evidence, SHORT, block, evidence, normalize, previous,
                          replies, vector)


def paired_files(b, prior, run, report):
    results = load(report)
    assert results["commitments"] == sealed(b, prior, run)
    assert results["inputs"] == load(run/"trained.json")
    assert results["frozen"] == load(run/"frozen.json")
    assert results["files"] == files(run/"free")
    return results


def match(run, backend, results):
    folder = run/backend
    receipt = load(folder/"matched.json")
    assert receipt["backend"] == backend
    assert receipt["source"] == digest(HERE/"reproduce_direct.py")
    assert receipt["trained"] == results["frozen"]["trained"]
    assert receipt["commitments"] == results["commitments"]
    recorded = files(folder)
    del recorded["matched.json"]
    assert recorded == receipt["files"]
    assert len(files(folder/"train")) == 6 and len(files(folder/"free")) == len(ARMS)
    for part in ("train", "free"):
        for name, h in files(folder/part).items():
            assert h == digest(run/part/name)
    return dict(receipt=digest(folder/"matched.json"), train=6, free=len(ARMS))


def memory(training, run, arm):
    # Recover stored answers, every prefix contest and the pooled END distribution.
    words, answers, prefixes, lengths, _ = checkpoint(run/"train"/(arm+".model"))
    ids = {w: i for i, w in enumerate(words)}
    unique = {}
    contests, stops = Counter(), Counter()
    winners = {}
    with (run/"train"/(arm+".credit")).open("rb") as f:
        for row in training:
            for q, a in zip(row["questions"], row["answers"]["input_text"], strict=True):
                block(f, "<II")
                positions = vector(f)
                block(f, "<5I")
                if positions:
                    stops[len(positions)] += 1
                    continue
                question = tuple(ids[w] for w in build.tokens(q))
                response = tuple(ids[w] for w in build.tokens(a))
                which = unique.setdefault(response, len(unique)+1)
                for n in range(len(question)+1):
                    key = question[:n]
                    contests[key, which] += 1
                    count = contests[key, which]
                    if count > winners.get(key, (0, 0))[1]:
                        winners[key] = which, count
        assert not f.read(1)
    assert [(), *unique] == answers and winners == prefixes
    assert lengths == [(stops[n], sum(v for k, v in stops.items() if k > n))
                       for n in range(1, max(stops)+1)]

    def offer(text):
        q = tuple(ids.get(w, -1) for w in build.tokens(text))
        for k in range(len(q), -1, -1):
            which, n = winners.get(q[:k], (0, 0))
            if n >= 2 or not k:
                return [words[i] for i in answers[which]]

    first_stop = next(i for i, (end, more) in enumerate(lengths, 1) if end >= more)
    return offer, dict(answers=len(unique), prefixes=len(prefixes), pooled_lengths=len(lengths),
                       pooled_end=first_stop, votes=lengths[first_stop-1])


def opportunity(lines, selected, gold, offered, correct, counts):
    # A necessary condition. Pointers may repeat and need not be adjacent.
    # Splitting the reply into space-separated units keeps normalization local.
    need = set(gold.split())
    recall = normalize(" ".join(offered)) == gold
    chosen = recall or need <= lines[selected]
    assert chosen or not correct
    counts["content"] += 1
    counts["offered_exact"] += recall
    counts["selected_or_recall"] += chosen
    counts["any_line_or_recall"] += recall or any(need <= line for line in lines)
    counts["whole_story_or_recall"] += recall or need <= set.union(*lines)
    counts["matched"] += correct


def point_result(recall, cycle, gold, pred):
    if recall:
        return "recall_correct" if gold == pred else "recall_miss"
    if cycle != ABSENT:
        return "cycle"
    a, y = gold.split(), pred.split()
    if a == y:
        return "exact"
    if not y or a[0] != y[0]:
        return "opening_miss"
    if y[:len(a)] == a:
        return "continued_past_answer"
    if a[:len(y)] == y:
        return "stopped_early"
    return "other_after_opening"


def diagnostics(b, prior, run, scores):
    training = build.dataset(b, "train")
    seen = {v for r in training for a in r["answers"]["input_text"]
            for v in (normalize(a), normalize(" ".join(build.tokens(a))))}
    known = {r["story"] for r in training}
    offers, stored = {}, {}
    for arm in ("full", "answer"):
        offers[arm], stored[arm] = memory(training, run, arm)
    streams = {a: replies(run/"free"/(a+".bin")) for a in ("full", "answer", "questions", "reset")}
    streams["prior_1"] = previous(prior, 1)
    groups, types, possible = defaultdict(list), defaultdict(Counter), defaultdict(Counter)
    joint, pointing, repeated = Counter(), Counter(), Counter()
    dialogue, selection = defaultdict(Counter), defaultdict(Counter)
    cycles, example = [], []
    for i, row in enumerate(build.dataset(b, "validation"), 1):
        mem, totals = Evidence(row["story"]), Counter()
        texts = [normalize(" ".join(line)) for line in mem.lines]
        lines = [set(line.split()) for line in texts]
        assert all(set(t.split()) == {w for s in line for w in normalize(s).split()}
                   for t, line in zip(texts, mem.lines, strict=True))
        for j, (q, y, target) in enumerate(zip(row["questions"], row["answers"]["input_text"],
                                              evidence(row), strict=True), 1):
            gold = normalize(y)
            kind = gold if gold in SHORT else "content"
            records = {name: next(stream) for name, stream in streams.items()}
            hits = {}
            for name, (at, recall, cycle, steps, words) in records.items():
                pred = normalize(" ".join(words))
                hit = hits[name] = cycle == ABSENT and pred == gold
                totals[name] += hit
                c = types[name]
                c[kind] += 1
                c[kind+"_exact"] += hit
                if kind == "content" and gold not in seen:
                    c["new_answer"] += 1
                    c["new_answer_exact"] += hit
                    if row["story"] not in known:
                        c["new_answer_and_story"] += 1
                        c["new_answer_and_story_exact"] += hit
                    assert not (recall and hit)
                if name in offers:
                    candidate = offers[name](q)
                    if recall:
                        assert words == candidate
                    if kind == "content":
                        opportunity(lines, at, gold, candidate, hit, possible[name])
                if name == "full":
                    groups[i, tuple(build.tokens(q))].append((gold, hit, at, tuple(words)))
                    if cycle != ABSENT:
                        cycles.append(dict(story=i, turn=j, sentence=at+1, emitted=len(steps),
                                           start=cycle, period=len(steps)-cycle))
                    if i == 48 and j in (10, 14):
                        example.append((at, tuple(words), gold))
                    if kind == "content" and " "+gold+" " in " "+texts[at]+" ":
                        pointing[point_result(recall, cycle, gold, pred)] += 1
            x, z = records["full"][0], records["answer"][0]
            category = ("same" if x == z else "gained" if x == target else
                        "lost" if z == target else "both_miss")
            subset = selection[category]
            subset["turns"] += 1
            for key in ("full", "answer"):
                subset[key] += hits[key]
            if kind == "content" and x == records["prior_1"][0] and " "+gold+" " in " "+texts[x]+" ":
                joint["available"] += 1
                for key in ("full", "prior_1"):
                    joint[key] += hits[key]
                joint["both"] += hits["full"] and hits["prior_1"]
        for name, n in totals.items():
            if name != "full":
                delta = totals["full"]-n
                dialogue[name]["more" if delta > 0 else "fewer" if delta < 0 else "same"] += 1
    assert all(next(s, None) is None for s in streams.values())
    assert example[0][:2] == example[1][:2] and example[0][2] != example[1][2]
    for g in groups.values():
        if len({r[0] for r in g}) > 1:
            repeated["groups"] += 1
            repeated["turns"] += len(g)
            repeated["different_sentence"] += len({r[2] for r in g}) > 1
            repeated["different_words"] += len({r[3] for r in g}) > 1
            repeated["all_correct"] += all(r[1] for r in g)
            repeated["exact"] += sum(r[1] for r in g)
    for name, c in types.items():
        assert sum(c[k+"_exact"] for k in (*SHORT, "content")) == scores[name]["exact"]
        assert c["content_exact"] == scores[name]["content_exact"]
    assert sum(pointing.values()) == scores["full"]["answer_in_sentence"]
    assert pointing["exact"]+pointing["recall_correct"] == scores["full"]["matched_in_sentence"]
    assert len(cycles) == scores["full"]["cycle"]
    return dict(stored=stored, opportunity=possible, types=types, dialogues=dialogue,
                same_sentence_with_answer=joint, selection=selection, in_sentence=pointing,
                conflicting_questions=repeated, cycles=cycles, repeated_48=True)


def verify(b, prior, original, run, first_path, path, dest):
    first = paired_files(b, prior, original, first_path)
    results = paired_files(b, prior, run, path)
    assert corrected(b, prior, run) == results["frozen"]["trained"]
    for name in ("arms", "prompts", "scorer"):
        assert first["frozen"][name] == results["frozen"][name]
    for name in ("full.tape", "answer.tape"):
        assert first["inputs"]["files"][name] == results["inputs"]["files"][name]
    assert first["inputs"]["inputs"] == results["inputs"]["inputs"]
    matches = {k: match(run, k, results) for k in ("arithmetic", "cells")}
    focus = load(run/"attention.json")
    assert focus["source"] == digest(HERE/"attention.py")
    assert focus["commitments"] == results["commitments"]
    assert focus["free"] == {a: 7983 for a in ARMS}
    clocks = {n: {arm: timing(folder/"train", arm) for arm in ("full", "answer")}
              for n, folder in (("original", original), ("aligned", run))}
    for arm, c in clocks["aligned"].items():
        assert c["kept_correct"] == focus["training"][arm]["correct_labelled"]
        assert c["updated_correct"] == c["missed_wrong"] == 0
    scores = results["scores"]
    post = diagnostics(b, prior, run, scores)
    assert results["commitments"] == sealed(b, prior, run)
    sources = build.sources([HERE/n for n in ("verify_direct.py", "reproduce_direct.py",
                                               "attention.py", "align.py", "score_direct.py")])
    totals = {k: sum(scores[a][k] for a in ARMS) for k in ("turns", "end", "cycle", "complete")}
    assert totals["turns"] == totals["end"]+totals["cycle"] == 7983*len(ARMS)
    save(dest, dict(original=digest(first_path), aligned=digest(path), sources=sources, matched=matches,
                    timing=clocks, attention=focus, diagnostics=post, totals=totals))
    print(totals, "verified", digest(dest))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 8:
        sys.exit("python -IB verify_direct.py BUILD_ROOT PRIOR FIRST RUN FIRST_RESULTS RESULTS NEW_RECEIPT")
    verify(*map(Path, sys.argv[1:]))
