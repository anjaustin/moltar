"""Score the new recordings and the old generator with a common whole-turn recount."""
from collections import Counter
from itertools import groupby
from math import fsum
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn_direct import (ABSENT, ARMS, HERE, build, digest, load, save, sealed)
from metrics import Evidence, SHORT, evidence, f1, normalize, responses, sequence


def block(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def vector(f):
    n, = block(f, "<Q")
    return block(f, f"<{n}I")


def replies(path):
    with path.open("rb") as f:
        while f.peek(1):
            selected, recalled, cycle = block(f, "<III")
            positions = vector(f)
            n, = block(f, "<I")
            words = ["".join(chr(k-1) for k in vector(f)) for _ in range(n)]
            assert recalled in (0, 1)
            assert (not positions and cycle == ABSENT) if recalled else len(positions) == n > 0
            assert cycle == ABSENT or 0 < cycle < len(positions)
            yield selected, recalled, cycle, positions, words


def previous(prior, seed):
    folder = prior/"free"/f"coqa-{seed}"
    file = folder/"reverse.bin"
    old = load(prior/"responses.json")["files"]
    for p in (file, file.with_suffix(".trace")):
        assert digest(p) == old[f"{folder.name}/{p.name}"]
    log = struct.iter_unpack("<4I", file.with_suffix(".trace").read_bytes())
    for seq, item in zip(responses(file), log, strict=True):
        yield item[0], None, ABSENT, (), sequence(seq)


def evaluate(rows, stream, seen, arm):
    c, runs = Counter(), Counter()
    scores, outcomes, witness = [], [], []
    for story_id, row in enumerate(rows, 1):
        mem = Evidence(row["story"])
        prior = last = None
        hits = []
        fresh = row["story"] not in seen
        c["conversations"] += 1
        c["fresh_conversations"] += fresh
        for j, (q, a, target) in enumerate(zip(row["questions"], row["answers"]["input_text"],
                                              evidence(row), strict=True), 1):
            at, recall, cycle, positions, words = next(stream)
            ended = cycle == ABSENT
            assert at == ABSENT or at < len(mem.lines)
            if arm == "lexical":
                assert at == mem.prompt(build.tokens(q))[0]
                if ended:
                    mem.reply(words)
            if positions:
                assert [mem.lines[at][k] for k in positions] == words
                c["nonadjacent"] += any(v != u+1 for u, v in zip(positions, positions[1:]))
            gold = normalize(a)
            ref = build.tokens(a)
            pred = normalize(" ".join(words))
            content = gold not in SHORT
            hit = ended and pred == gold
            found = at == target
            scores.append(f1(pred, gold) if ended else 0.)
            hits.append((hit, content))
            outcomes.append((hit, found, content, at, tuple(words), ended, j == 1))
            if story_id == 48 and j in (10, 14):
                witness.append(dict(turn=j, sentence=at+1 if at != ABSENT else None,
                                    target=target+1, exact=hit, cycle=not ended))
            c["turns"] += 1
            c["end"] += ended
            c["cycle"] += not ended
            c["exact"] += hit
            c["literal_match"] += ended and words == ref
            c["content"] += content
            c["content_exact"] += content and hit
            c["later"] += j > 1
            c["later_exact"] += j > 1 and hit
            c["later_content_exact"] += j > 1 and hit and content
            c["annotated"] += target is not None
            c["evidence"] += found
            c["missing_line"] += at == ABSENT
            c["content_with_evidence"] += found and content
            c["content_exact_with_evidence"] += found and content and hit
            c["role_marker"] += bool(set(words) & {"@Q", "@A"})
            c["empty"] += ended and not words
            c["same_reply_as_last"] += ended and words == last
            c["consecutive_repeat"] += any(x == y for x, y in zip(words, words[1:]))
            c["fresh"] += fresh
            c["fresh_exact"] += fresh and hit
            c["fresh_content"] += fresh and content
            c["fresh_content_exact"] += fresh and content and hit
            c["opening_match"] += bool(words) and words[0] == ref[0]
            c["units"] += len(words)
            c["longest_ended"] = max(c["longest_ended"], len(words) if ended else 0)
            if recall is not None:
                c["recalled"] += recall
                c["recall_exact"] += bool(recall) and hit
                c["point_exact"] += not recall and hit
                c["point_content_exact"] += not recall and hit and content
            if target is not None and prior is not None:
                kind = "same" if target == prior else "changed"
                c[kind+"_target"] += 1
                c[kind+"_found"] += found
                c[kind+"_exact"] += hit
            if at != ABSENT and content:
                text = normalize(" ".join(mem.lines[at]))
                if " "+gold+" " in " "+text+" ":
                    c["answer_in_sentence"] += 1
                    c["matched_in_sentence"] += hit
            prior, last = target, words if ended else None
        c["complete"] += all(x for x, _ in hits)
        for correct, group in groupby(hits, key=lambda a: a[0]):
            if correct:
                run = list(group)
                runs[len(run)] += 1
                c["three_including_content"] += len(run) >= 3 and any(y for _, y in run)
    assert next(stream, None) is None and c["turns"] == 7983 and c["conversations"] == 500
    assert c["content"] == 6297 and c["annotated"] == 7918
    return dict(**c, f1=fsum(scores)/len(scores), longest=max(runs, default=0),
                exact_runs=runs, conversation_48=witness), outcomes


def compare(full, other):
    c = Counter()
    for a, b in zip(full, other, strict=True):
        assert a[2] == b[2]
        for k, i in (("exact", 0), ("evidence", 1)):
            c[k+"_gained"] += a[i] and not b[i]
            c[k+"_lost"] += b[i] and not a[i]
        c["content_gained"] += a[2] and a[0] and not b[0]
        c["content_lost"] += a[2] and b[0] and not a[0]
        c["changed_sentence"] += a[3] != b[3]
        c["changed_reply"] += a[4:6] != b[4:6]
    return c


def train_counts(path, rows, arm):
    log = replies(path/(arm+".bin"))
    c, updates = Counter(), Counter()
    with (path/(arm+".credit")).open("rb") as f:
        for story in rows:
            mem = Evidence(story["story"])
            for a, target in zip(story["answers"]["input_text"], evidence(story), strict=True):
                selected, recall, cycle, positions, y = next(log)
                at, exact = block(f, "<II")
                steps = vector(f)
                changes = block(f, "<5I")
                for name, n in zip(("attention", "route", "opening", "order", "stop"), changes, strict=True):
                    updates[name] += n
                if arm == "full":
                    assert at == (ABSENT if target is None else target)
                else:
                    assert exact == 0
                if steps:
                    assert [mem.lines[at][k] for k in steps] == build.tokens(a)
                if positions:
                    assert [mem.lines[selected][k] for k in positions] == y
                c["turns"] += 1
                c["labelled_attention"] += at != ABSENT
                c["unique_content_in_span"] += exact == 1 and normalize(a) not in SHORT
                c["point"] += bool(steps)
                c["recall"] += not steps
                c["order"] += max(0,len(steps)-1)
                c["nonadjacent"] += any(v != u+1 for u, v in zip(steps, steps[1:]))
                c["stop"] += len(steps)
                c["prior_cycles"] += cycle != ABSENT
                c["prior_exact"] += cycle == ABSENT and normalize(" ".join(y)) == normalize(a)
                c["prior_evidence"] += selected == target
        assert not f.read(1) and next(log, None) is None
    assert c["turns"] == 108647
    if arm == "full":
        assert c["unique_content_in_span"] == 65487
    return dict(**c, vote_changes=updates, model_bytes=(path/(arm+".model")).stat().st_size)


def score(b, prior, out, dest):
    lock = sealed(b, prior, out)
    train = build.dataset(b, "train")
    training = {a: train_counts(out/"train", train, a) for a in ("full", "answer")}
    seen = {r["story"] for r in train}
    rows = build.dataset(b, "validation")
    results, outcomes, pairs = {}, {}, {}
    old = load(HERE.parent/"results.json")["coqa"]
    for arm in ARMS:
        stream = replies(out/"free"/(arm+".bin"))
        results[arm], outcomes[arm] = evaluate(rows, stream, seen, arm)
    for seed in range(1,5):
        name = f"prior_{seed}"
        current, outcomes[name] = evaluate(rows, previous(prior, seed), seen, name)
        historical = old["seeds"][str(seed)]["scores"]["reverse"]
        assert all(historical[k] == current[k] for k in historical.keys() & current.keys() if k != "exact_runs")
        assert {int(k): n for k, n in historical["exact_runs"].items()} == current["exact_runs"]
        results[name] = current
    for arm in outcomes:
        if arm == "full":
            continue
        c = pairs[arm] = compare(outcomes["full"], outcomes[arm])
        assert c["exact_gained"]-c["exact_lost"] == results["full"]["exact"]-results[arm]["exact"]
        if arm in ("questions", "reset"):
            assert all(x == y for x, y in zip(outcomes["full"], outcomes[arm], strict=True) if x[-1])
    assert lock == sealed(b, prior, out)
    data = dict(training=training, scores=results, full_vs=pairs, modal=old["modal"]["scores"]["exact"],
                inputs=load(out/"trained.json"), frozen=load(out/"frozen.json"),
                commitments=lock, files=load(out/"committed.json")["files"])
    save(dest, data)
    print("Training:", training)
    for k, v in results.items():
        print(k, "exact, content, F1, evidence, end, complete:", v["exact"], v["content_exact"],
              v["f1"], v["evidence"], v["end"], v["complete"])
    print("Full vs answer only:", pairs["answer"], digest(dest))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB score_direct.py BUILD_ROOT PRIOR RUN NEW_OUTPUT")
    score(*map(Path,sys.argv[1:]))
