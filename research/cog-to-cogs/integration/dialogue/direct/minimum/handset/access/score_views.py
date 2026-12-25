"""Check the sealed two-view experiment with independent one-turn votes and histories."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_views import HERE, MODES, check, modes, outputs
from crosscheck import combine
from prefix import ABSENT, build, digest, files, labels, load, replies, save, score
from score_access import Evidence, delta, evidence, model, outcomes, partitions
sys.path.insert(0, str(HERE.parent))
from trace import openings, sentences


def seal(b, out):
    meta = check(b, out)
    setup, record, clean = [load(out/n) for n in ("setup.json", "recorded.json", "cleanup.json")]
    assert setup["frozen"] == digest(out/"frozen.json") and record["setup"] == digest(out/"setup.json")
    assert record["logs"] == files(out/"logs") and set(record["logs"]) == outputs(meta["inputs"])
    assert clean["absent"] and not (out/"owner.json").exists()
    assert clean["removed"] == {**meta["staged"], **record["logs"]}
    for k in ("identity", "links", "names", "config"):
        assert clean["before"][k] == clean["after"][k]
    assert clean["before"]["identity"] == ["2000", "devonn", "34"]
    for cmd, event in zip(meta["commands"], record["readings"], strict=True):
        assert cmd == event["cmd"] and event["elapsed_ns"] > 0 and event["peak_kib"] > 0
        assert event["state"]["Thermal Status"] == "0" and event["state"]["BatteryLevelLow"] == "false"
    prior = b/"access-phone-01/logs"
    for ext in ("model", "bin", "credit"):
        assert digest(prior/f"t2.{ext}") == record["logs"][f"t2.{ext}"]
    assert digest(prior/"p2-0.model") == record["logs"]["t2-compact.model"]
    for mode, mask in (("original", 0), ("lexical", 8), ("live", 15)):
        assert digest(prior/f"p2-{mask}-answer.bin") == record["logs"][f"t2-{mode}.bin"]
    return meta["inputs"], dict(frozen=setup["frozen"], setup=record["setup"], recorded=digest(out/"recorded.json"),
                                cleanup=digest(out/"cleanup.json"), files=len(record["logs"]),
                                removed=len(clean["removed"]))


def learn(b, out, item, row, dest):
    """Recreate the tape and ordinary training files. Rebuild both compact banks from text."""
    t, j = item["turn"], item["question"]-1
    mem = Evidence(row["story"])
    q, y = build.tokens(row["questions"][j]), build.tokens(row["answers"]["input_text"][j])
    assert len(y) == 1
    tape = dest/f"t{t}.tape"
    with tape.open("xb") as f:
        build.write(f, [1])
        build.send(f, build.tokens(row["story"]))
        build.write(f, [1])
        build.send(f, q)
        build.send(f, y)
        build.write(f, [0])
    assert digest(tape) == digest(out/"stage"/tape.name)
    subprocess.run([b/"direct-02/train/reader", "train", tape, dest/f"t{t}", "answer", "-"],
                   check=True, stdout=subprocess.DEVNULL)
    for ext in ("model", "bin", "credit"):
        assert digest(dest/f"t{t}.{ext}") == digest(out/"logs"/f"t{t}.{ext}")
    path = out/"logs"/f"t{t}-compact.model"
    blank = model(b/"minimum-phone-01/logs/blank.model")[0]
    assert combine(blank, dest/f"t{t}.model", 0) == path.read_bytes()
    _, banks, counts = model(path)
    label = next(i for i, words in enumerate(mem.lines) if y[0] in words)
    choices = list(sentences(mem, q, 0, ABSENT, mem.prompt(q)[0]))
    words = list(openings(mem, q, label))

    def correction(options, target, bank):
        w = Counter(options[target])
        w.subtract(options[0])
        w = {k: n for k, n in w.items() if n}
        assert sorted(((f << 56)+(x << 28)+z, v) for (f, x, z), v in w.items()) == bank
        return w

    attention = correction(choices, label, banks[0])
    opening = correction(words, mem.lines[label].index(y[0]), banks[2])
    for f, other in ((2, 1), (14, 6), (16, 11), (18, 10)):
        conditional = {x if k == 2 else z: v for (k, x, z), v in attention.items() if k == f}
        assert conditional == {x: v for (k, x, z), v in attention.items() if k == other}
    assert item["sign"] == attention.get((10, 1, 0), 0) == -attention.get((10, 0, 0), 0)
    return counts, attention, opening


def ranking(mem, q, turn, prior, mode, now, current, lexical, w):
    # Keep all original votes. On follow-ups add the *partner's* learned
    # coefficient once, only for restored signals. First turns already have both.
    scores = []
    for i, keys in enumerate(sentences(mem, q, turn, prior, lexical)):
        value = sum(w.get(k, 0) for k in keys)
        if turn and mode != "original":
            selected = current if mode in ("split", "fresh-lex") else lexical
            value += w.get((10, int(i == selected), 0), 0)
            if mode != "lexical":
                evidence_now = now if mode in ("split", "fresh-q") else mem
                value += w.get((11, evidence_now.q[i].bit_length(), 0), 0)
                value += sum(w.get(k, 0) for k in keys if k[0] in (1, 6))
        scores.append(value)
    return scores


def detail(scores, i):
    winner = scores.index(max(scores))
    return dict(winner=winner+1, score=scores[winner], tied=scores.count(scores[winner]) > 1,
                target=i+1, target_score=scores[i], target_margin=scores[i]-max(scores[:i]+scores[i+1:]))


def replay(job):
    b, out, t, focus, start, watch = job
    streams = {m: replies(out/"logs"/f"t{t}-{m}.bin") for m in modes(t)}
    stats, examples = {m: Counter() for m in streams}, {m: [] for m in streams}
    for story, row in enumerate(build.dataset(b, "validation", answers=False), 1):
        now = Evidence(row["story"])
        histories = {m: Evidence(row["story"]) for m in streams}
        prior = dict.fromkeys(streams, ABSENT)
        for j, text in enumerate(row["questions"]):
            q = build.tokens(text)
            current = now.prompt(q, "reset")[0]
            first, cached = None, {}
            for mode, stream in streams.items():
                mem = histories[mode]
                lexical = mem.prompt(q)[0]
                scores = ranking(mem, q, j, prior[mode], mode, now, current, lexical, focus)
                at = scores.index(max(scores))
                if at not in cached:
                    cached[at] = [sum(start.get(k, 0) for k in opts) for opts in openings(mem, q, at)]
                costs = cached[at]
                pos = costs.index(max(costs))
                word = mem.lines[at][pos]
                reply = (at, 0, ABSENT, (pos,), [word])
                assert next(stream) == reply, (t, mode, story, j+1)
                if not j:
                    if first is None:
                        first = (scores, reply)
                    assert (scores, reply) == first
                c = stats[mode]
                c["decisions"] += 1
                c["sentences"] += len(scores)
                c["attention_ties"] += scores.count(scores[at]) > 1
                c["word_ties"] += costs.count(costs[pos]) > 1
                c["different_selectors"] += lexical != current
                c["two_distinct_nominations"] += lexical != current and ABSENT not in (lexical, current)
                if t == 2 and story == watch["story"] and j+1 in watch["turns"]:
                    k = watch["turns"].index(j+1)
                    target = watch["sentences"][k]-1
                    lines = sorted({lexical, current, target, at}-{ABSENT})
                    examples[mode].append(dict(turn=j+1, live=lexical+1, current=current+1,
                        attention=detail(scores, target), opening=pos+1, opening_score=costs[pos],
                        opening_margin=costs[pos]-max(costs[:pos]+costs[pos+1:]),
                        evidence=[dict(sentence=i+1, score=scores[i], new=now.q[i],
                                       past=mem.q[i]-now.q[i], private=mem.a[i]) for i in lines]))
                prior[mode] = at
                mem.reply([word])
    assert all(next(s, None) is None for s in streams.values())
    assert all(c["decisions"] == 7983 for c in stats.values())
    return stats, examples


def summarize(group, mode, reference):
    c = Counter()
    for row in group:
        a, z = row["results"][mode], row["results"][reference]
        d = a["against"][reference]
        net = a["totals"]["exact"]-z["totals"]["exact"]
        assert net == d["exact_gained"]-d["exact_lost"]
        c["better" if net > 0 else "worse" if net < 0 else "same"] += 1
        c["before"] += z["totals"]["exact"]
        c["after"] += a["totals"]["exact"]
        c["identical_answers"] += not d["changed_reply"]
        for k in ("exact_gained", "exact_lost", "evidence_gained", "evidence_lost", "changed_reply"):
            c[k] += d[k]
    return c


def assess(b, out):
    inputs, receipt = seal(b, out)
    train = build.dataset(b, "train")
    pair, = load(HERE.parents[1]/"results.json")["witness"]["examples"]
    cases, jobs = [], []
    with TemporaryDirectory(dir=out) as tmp:
        for row in inputs["lessons"]:
            counts, focus, start = learn(b, out, row, train[row["story"]-1], Path(tmp))
            cases.append(dict(**row, model=counts, results={}))
            jobs.append((b, out, row["turn"], focus, start, pair))
    groups = labels(b)
    passages = [(Evidence(r["story"]).lines, list(evidence(r))) for r in build.dataset(b, "validation")]
    reset = outcomes(b/"access-phone-01/logs/reset-0.bin", groups, passages)
    with ProcessPoolExecutor(4) as pool:
        checked = pool.map(replay, jobs)
        for case in cases:
            t = case["turn"]
            turns = {}
            for mode in modes(t):
                path = out/"logs"/f"t{t}-{mode}.bin"
                raw = score(path, groups)
                turns[mode] = outcomes(path, groups, passages)
                assert raw["exact"] == sum(a[0] for a in turns[mode])
                raw["evidence"] = sum(a[1] for a in turns[mode])
                raw["later"] = sum(a[0] and not a[6] for a in turns[mode])
                case["results"][mode] = dict(totals=raw)
            for mode, replies_for_mode in turns.items():
                item = case["results"][mode]
                item["against"] = {ref: delta(replies_for_mode, turns[ref])
                                   for ref in ("original", "live", "lexical") if ref != mode}
                if t == 2:
                    item["correct_by_previous_result"] = partitions(turns["original"], reset, replies_for_mode)
                    item["against"]["reset"] = delta(replies_for_mode, reset)
                if not case["sign"] and mode == "lexical":
                    assert replies_for_mode == turns["original"]
        for case, (stats, examples) in zip(cases, checked, strict=True):
            for mode, data in case["results"].items():
                data["replay"] = stats[mode]
                if examples[mode]:
                    data["example"] = examples[mode]
    aggregate = {m: {ref: summarize(cases[1:], m, ref) for ref in ("original", "live", "lexical") if m != ref}
                 for m in MODES[1:]}
    assert (inputs, receipt) == seal(b, out)
    passes = [r for case in cases for r in case["results"].values()]
    assert len(passes)+4*len(cases) == receipt["files"]
    return dict(receipt=receipt, inputs=inputs, scorer=digest(Path(__file__)), cases=cases, aggregate=aggregate,
                passes=len(passes), turns=sum(r["replay"]["decisions"] for r in passes),
                candidates=sum(r["replay"]["sentences"] for r in passes))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB score_views.py BUILD_ROOT CAPTURE NEW_JSON")
    root, folder, dest = [Path(p).resolve() for p in sys.argv[1:]]
    data = assess(root, folder)
    save(dest, data)
    for m, r in data["cases"][0]["results"].items():
        print(m, r["totals"]["exact"], r["correct_by_previous_result"], r["totals"]["new_pair"])
    print("Next 25 lessons:", data["aggregate"]["split"])
    print(data["turns"], "sentence and word choices verified;", digest(dest))
