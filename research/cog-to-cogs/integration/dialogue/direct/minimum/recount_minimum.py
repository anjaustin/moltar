"""Check each minimum against all smaller prefixes and preserve both successful and failed trials."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix import (ABSENT, HERE, ORDERS, SHORT, TOTAL, block, build, check_batch, digest, files,
                    initial, labels, load, lock, normalize, replies, save, vector)
from align import compile_source
from attention import Evidence, candidates, checkpoint, replay
from cover import missing
from score_direct import evaluate
import once
import two

FIELDS = ("exact", "content", "new", "cycle", "complete", "varied", "pair", "new_pair", "recalled")


def cells(b, prior, run, folder, name):
    """Repeat the independent trials with the parent's explicit one-bit switch circuits."""
    dest = folder/"cells"
    dest.mkdir()
    trials = dest/"trials"
    trials.mkdir()
    source = dest/(name+".cpp")
    source.write_bytes((HERE/source.name).read_bytes())
    (dest/"learner.h").write_bytes((folder/"learner.h").read_bytes())
    for f in ("votes.h", "features.h"):
        assert digest(run/"cells"/f) == load(run/"cells/matched.json")["files"][f]
        (dest/f).write_bytes((run/"cells"/f).read_bytes())
    compile_source(b, prior, source, dest/"reader")
    subprocess.run([dest/"reader", run/"train/answer.tape", trials], check=True)
    assert files(trials) == files(folder/"trials")
    save(dest/"matched.json", dict(parent=digest(folder/"recorded.json"), files=files(dest)))


def trial(b, prior, run, folder, name):
    meta = load(folder/"frozen.json")
    assert meta["inputs"] == lock(b, prior, run) and meta["audit"] == digest(HERE/(name+".py"))
    assert all(digest(folder/k) == h for k, h in meta["files"].items())
    assert digest(folder/(name+".cpp")) == digest(HERE/(name+".cpp"))
    assert (folder/"learner.h").read_text() == (run/"train/aligned.cpp").read_text().partition("\nint main(")[0]
    receipt = digest(folder/"recorded.json")
    logs = files(folder/"trials")
    assert load(folder/"recorded.json") == dict(frozen=digest(folder/"frozen.json"), records=logs)
    if not (folder/"cells").exists():
        cells(b, prior, run, folder, name)
    replay = folder/"cells"
    matched = load(replay/"matched.json")
    assert matched["parent"] == receipt and all(digest(replay/k) == h for k, h in matched["files"].items())
    for f in ("learner.h", name+".cpp"):
        assert digest(folder/f) == digest(replay/f)
    for f in ("votes.h", "features.h"):
        assert digest(replay/f) == digest(run/"cells"/f)
    assert files(replay/"trials") == logs
    results = load(folder/"results.json")
    assert results["recorded"] == receipt
    if name == "once":
        assert results == dict(recorded=receipt, **once.check(b, folder/"trials"))
        for stats in results["choice"].values():
            assert stats["beats_previous"] == stats["initial_wrong"]
        # Check which target lengths actually led to the repeated states.
        after = replies(folder/"trials/after.bin")
        for row in build.dataset(b, "train"):
            for text in row["answers"]["input_text"]:
                _, recall, cycle, _, _ = next(after)
                assert (cycle != ABSENT) == (not recall and len(build.tokens(text)) > 1)
    else:
        assert meta["plan"] == digest(HERE/"STOP.md")
        assert results["counts"] == two.check(b, folder/"trials")
    return dict(**results, cell_files=len(logs), matched=digest(replay/"matched.json"))


def boundary(points, key):
    mark, threshold = ("normal", 874) if key == "exact" else ("reset", 0)
    values = {k: v[mark][key] for k, v in points.items() if mark in v}
    start = min(k for k, n in values.items() if n > threshold)
    assert all(values[k] <= threshold for k in range(start))
    return dict(first=start, previous=values[start-1], result=values[start],
                next_measured_miss=min((k for k, n in values.items() if k > start and n <= threshold),
                                       default=None))


def witness(b, folder):
    # Recount every possible pair, independently of the distinct-set shortcut.
    rows = labels(b)
    d = folder/"records/single-1"
    path = d/"fit.model"
    words, answers, prefixes, lengths, weights = checkpoint(path)
    assert answers == [()] and not prefixes and lengths == [(1, 0)]
    ids = {w: i for i, w in enumerate(words)}
    row = build.dataset(b, "train")[0]
    mem = Evidence(row["story"])
    j = load(folder/"frozen.json")["single_turn"]-1
    question = build.tokens(row["questions"][j])
    options = list(candidates(mem, question, 0, ABSENT, mem.prompt(question)[0], ids))
    with (d/"fit.credit").open("rb") as f:
        at, _ = block(f, "<II")
        assert len(vector(f)) == 1 and block(f, "<5I") == (2, 0, 2, 0, 0)
    difference = Counter(options[at])
    difference.subtract(options[0])
    assert weights == dict(difference)
    decisions = replay(build.dataset(b, "validation"), replies(d/"reset.bin"), ids, weights, "reset")
    nonzero = {}
    with path.open("rb") as f:
        for _ in range(block(f, "<I")[0]-1):
            vector(f)
        assert block(f, "<I") == (1,) and vector(f) == () and block(f, "<I") == (0,)
        assert block(f, "<Q") == (1,) and block(f, "<II") == (1, 0)
        for name in ("attention", "source", "opening", "order", "continue"):
            nonzero[name] = sum(block(f, "<Qq")[1] != 0 for _ in range(block(f, "<Q")[0]))
        assert not f.read(1)
    stream = replies(d/"reset.bin")
    pairs, strict, examples = 0, 0, []
    constant = Counter()
    for i, row in enumerate(rows, 1):
        # Post-run upper bound for any deterministic question-blind answer
        # with history reset, even if allowed a distinct answer per story.
        for key, answers in (("all", [g for _, g, _ in row]),
                             ("content", [g for _, g, _ in row if g not in SHORT]),
                             ("new", [g for _, g, fresh in row if fresh])):
            constant[key] += max(Counter(answers).values(), default=0)
        found = []
        for j, (q, gold, fresh) in enumerate(row, 1):
            at, recall, cycle, positions, words = next(stream)
            assert not recall and cycle == ABSENT and len(positions) == 1
            if gold not in SHORT and gold == normalize(" ".join(words)):
                found.append((j, q, gold, fresh, at+1, positions[0]+1))
        options = [(x, y) for x, y in combinations(found, 2) if x[1] != y[1] and x[2] != y[2]]
        pairs += bool(options)
        qualified = [(x, y) for x, y in options if x[3] and y[3]]
        strict += bool(qualified)
        if qualified:
            examples.append(dict(story=i, turns=[z[0] for z in qualified[0]],
                                 sentences=[z[4] for z in qualified[0]], positions=[z[5] for z in qualified[0]]))
    assert next(stream, None) is None
    return dict(pair=pairs, new_pair=strict, examples=examples, nonzero=nonzero, attention=decisions,
                best_fixed_per_story=constant)


def transfer(b, first, extra, data, minima):
    # Check the boundary recordings against the original whole-dialogue scorer.
    rows = build.dataset(b, "validation")
    known = {r["story"] for r in build.dataset(b, "train")}
    tested = []
    for name, criteria in minima.items():
        for k in (criteria["exact"]["first"]-1, criteria["exact"]["first"]):
            file = f"records/{name}-{k}/normal.bin"
            path = first/file if (first/file).is_file() else extra/file
            old, _ = evaluate(rows, replies(path), known, name)
            v = data[name][k]["normal"]
            assert all(old[key] == v[key] for key in ("turns", "exact", "recalled", "cycle", "complete"))
            assert old["content_exact"] == v["content"]
            tested.append(f"{name}-{k}")
    # A different story order provides a second, out-of-training example
    # of what exactly two lessons can do. Keep literal and normalized separate.
    stream = replies(first/"records/back-2/normal.bin")
    counts = Counter()
    for row, group in zip(rows, labels(b), strict=True):
        for text, (_, gold, new) in zip(row["answers"]["input_text"], group, strict=True):
            _, recall, cycle, _, words = next(stream)
            if not recall and cycle == ABSENT and len(words) > 1:
                hit = normalize(" ".join(words)) == gold
                counts["multi_ended"] += 1
                counts["normalized"] += hit
                counts["new"] += hit and new
                counts["literal"] += words == build.tokens(text)
                counts["multiple_normalized_words"] += hit and len(gold.split()) > 1
    assert next(stream, None) is None
    return dict(checked=tested, reverse_two=counts)


def combine(b, prior, run, first, extra, one, twice, dest):
    frozen = lock(b, prior, run)
    data, receipts = {}, []
    for folder in (first, extra):
        info = check_batch(b, prior, run, folder)
        result = load(folder/"scores.json")
        assert result["sealed"] == digest(folder/"sealed.json")
        if folder == first:
            jobs = initial()
        else:
            assert result["parent"] == digest(first/"scores.json")
            assert result["source"] == digest(HERE/"cover.py")
            jobs = missing(load(first/"scores.json")["scores"])
        assert info["jobs"] == list(map(list, jobs))
        receipts.append(dict(sealed=result["sealed"], scores=digest(folder/"scores.json"), jobs=len(jobs)))
        for name, k, reset in jobs:
            item = result["scores"][name][str(k)]
            assert ("reset" in item) == reset
            if k in data.get(name, {}):
                assert data[name][k]["normal"] == item["normal"]
            data.setdefault(name, {})[k] = item
            if name == "single":
                continue
            # Averaging depends on prefix length. The live forecasts and feedback must not.
            d = folder/"records"/f"{name}-{k}"
            end = first/"records"/f"{name}-{TOTAL}"
            for filename in ("fit.bin", "fit.credit"):
                raw = (d/filename).read_bytes()
                with (end/filename).open("rb") as f:
                    assert raw == f.read(len(raw))
    checks = witness(b, first)
    special = data["single"][1]["reset"]
    assert checks["pair"] == special["pair"] and checks["new_pair"] == special["new_pair"]
    minima, trajectories = {}, {}
    for name in ORDERS:
        minima[name] = {key: boundary(data[name], key) for key in ("exact", "pair", "new_pair")}
        assert data[name][0]["normal"] == data[name][0]["reset"] == data["answer"][0]["normal"]
        assert data[name][0]["reset"]["varied"] == 0
    for name, points in data.items():
        trajectories[name] = {}
        for arm in ("normal", "reset"):
            trajectories[name][arm] = {k: [v[arm][key] for key in FIELDS]
                                        for k, v in points.items() if arm in v}
    immediate = trial(b, prior, run, one, "once")
    repeated = trial(b, prior, run, twice, "two")
    recheck = transfer(b, first, extra, data, minima)
    assert frozen == lock(b, prior, run)
    save(dest, dict(inputs=frozen, batches=receipts, minima=minima, witness=checks, once=immediate,
                    two=repeated, recheck=recheck, fields=FIELDS, trajectories=trajectories,
                    sources=build.sources(sorted(p for p in HERE.iterdir() if p.suffix in (".py", ".cpp"))
                                          + [HERE/"STOP.md"])))
    print(minima, checks, digest(dest))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 9:
        sys.exit("python -IB recount_minimum.py BUILD_ROOT PRIOR RUN INITIAL EXTRA ONE TWO NEW_RESULTS")
    combine(*map(Path, sys.argv[1:]))
