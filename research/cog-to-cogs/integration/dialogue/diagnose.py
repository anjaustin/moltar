"""Post-run diagnostics. Read the existing tapes; never change a forecast or score."""
from collections import Counter, defaultdict
from math import fsum, log2
from pathlib import Path
from struct import iter_unpack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import (ABSENT, Evidence, SEEDS, SHORT, build, evidence, normalize,
                     responses, sequence)


def overlap(b, rows):
    training = build.dataset(b, "train")
    stories = {r["story"] for r in training}
    dialogs = {(r["story"], tuple(r["questions"])) for r in training}
    questions = {(r["story"], q) for r in training for q in r["questions"]}
    turns = {(r["story"], q, a) for r in training
             for q, a in zip(r["questions"], r["answers"]["input_text"], strict=True)}
    counts = Counter(distinct_train=len(stories), distinct_validation=len({r["story"] for r in rows}))
    for row in rows:
        s = row["story"]
        counts["shared_stories"] += s in stories
        counts["shared_dialogues"] += (s, tuple(row["questions"])) in dialogs
        for q, a in zip(row["questions"], row["answers"]["input_text"], strict=True):
            counts["shared_story_turns"] += s in stories
            counts["shared_question"] += (s, q) in questions
            counts["shared_answer"] += (s, q, a) in turns
    return counts


def openings(out, rows):
    records = iter_unpack("<6d", (out/"observed/full.probs").read_bytes())
    first, later, changed = [], [], []
    answers = 0
    for i, row in enumerate(rows, 1):
        for j, answer in enumerate(row["answers"]["input_text"], 1):
            events = [next(records) for _ in range(len(build.tokens(answer))+1)]
            gains = [log2(p[2]/p[0]) for p in events]
            first.append(gains[0])
            later.extend(gains[1:])
            answers += any(gains)
            if gains[0]:
                changed.append(dict(story=i, turn=j, saved=gains[0]))
    assert next(records, None) is None
    return dict(changed=changed, affected_turns=answers, first_saved=fsum(first), later_saved=fsum(later))


def collisions(groups):
    # A fixed deterministic output can match at most the modal target in
    # each equivalence class. This is conditional on these recorded states.
    return dict(prefixes=len(groups), conflicting=sum(len(g) > 1 for g in groups.values()),
                unavoidable_misses=sum(sum(g.values())-max(g.values()) for g in groups.values()))


def trace(out, rows, seed):
    folder = out/"free"/f"coqa-{seed}"
    log = iter_unpack("<4I", (folder/"reverse.trace").read_bytes())
    replies = responses(folder/"reverse.bin")
    seen, targets, observed = {}, defaultdict(Counter), defaultdict(Counter)
    counts, marker_sources = Counter(), Counter()
    witness = []
    for i, row in enumerate(rows, 1):
        private, external = Evidence(row["story"]), Evidence(row["story"])
        for j, (q, a, target) in enumerate(zip(row["questions"], row["answers"]["input_text"],
                                              evidence(row), strict=True), 1):
            selected, _, _, _ = next(log)
            reply = next(replies)
            y = sequence(reply)
            question = build.tokens(q)
            line, p = private.prompt(question)
            assert line == selected
            other, r = external.prompt(question)
            private.reply(y)
            external.reply(build.tokens(a))
            ref = normalize(a)
            right = ref == normalize(" ".join(y))
            targets[tuple(p)][ref] += 1
            observed[tuple(r)][ref] += 1
            assert seen.setdefault(tuple(p), reply) == reply
            if ref not in SHORT and line != ABSENT:
                sentence = normalize(" ".join(private.lines[line]))
                if " "+ref+" " in " "+sentence+" ":
                    counts["answer_in_sentence"] += 1
                    counts["matched_in_sentence"] += right
            first = next((item for item in reply if item[2] in ("@Q", "@A")), None)
            if first:
                source, depth, marker = first
                name = ("corpus", "private", "spelling", "mem")[source]
                marker_sources[f"{name}_{'suffix' if depth else 'base'}_{marker}"] += 1
                counts["markers"] += 1
                counts["both_markers"] += "@Q" in y and "@A" in y
                counts["matched_with_marker"] += right
            if i == 48 and j in (10, 14):
                witness.append((tuple(p), reply, ref, dict(turn=j, free=line+1, reference_history=other+1,
                                                          annotated=target+1, units=len(y), exact=right)))
    assert next(log, None) is next(replies, None) is None
    assert len(witness) == 2 and witness[0][:2] == witness[1][:2] and witness[0][2] != witness[1][2]
    return dict(counts=counts, first_marker=marker_sources, free=collisions(targets),
                reference_history=collisions(observed), conversation_48=[v[3] for v in witness])


def diagnose(b, out):
    rows = build.dataset(b, "validation")
    return dict(overlap=overlap(b, rows), openings=openings(out, rows),
                seeds={k: trace(out, rows, k) for k in SEEDS})
