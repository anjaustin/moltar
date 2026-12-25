"""Predeclared scoring of sealed, complete replies and conditional probabilities."""
from collections import Counter
from itertools import groupby
from math import fsum, isclose, log2
from pathlib import Path
import re
from string import punctuation
from struct import iter_unpack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import (COQA, HISTORIES, RULES, SEEDS, WIKI, build, digest, load,
                        recorded, save)
from audit import ABSENT, Evidence, topic
from record import parts, responses
from run import scoring

STRIP = str.maketrans("", "", punctuation)
SHORT = {"", "yes", "no", "unknown"}


def normalize(s):
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s.lower().translate(STRIP)).split())


def f1(a, b):
    if not a or not b:
        return float(a == b)
    p, q = a.split(), b.split()
    return 2*sum((Counter(p) & Counter(q)).values())/(len(p)+len(q))


def mode(b):
    return Counter(normalize(s) for r in build.dataset(b, "train")
                   for s in r["answers"]["input_text"]).most_common(1)[0]


def evidence(row):
    # Use the first sentence touched by a nonblank token of the annotated
    # character span. Missing or invalid offsets are counted separately.
    story = row["story"]
    locations, i = [], 0
    for m in re.finditer(r"\w+|[^\w\s]", story):
        locations.append((m.start(), m.end(), i))
        i += m.group() in (".", "?", "!")
    a = row["answers"]
    for start, end in zip(a["answer_start"], a["answer_end"], strict=True):
        yield next((j for x, y, j in locations if 0 <= start < end <= len(story)
                    and y > start and x < end), None)


def sequence(seq):
    assert seq[-1][2] is None
    return [w for _, _, w in seq[:-1]]


def compare(a, b):
    scores = Counter()
    for (x, p, h, r), (y, q, k, s) in zip(a, b, strict=True):
        scores["sentence_changed"] += p != q
        scores["reply_changed"] += x != y
        scores["exact_gained"] += h and not k
        scores["exact_lost"] += k and not h
        scores["evidence_gained"] += r and not s
        scores["evidence_lost"] += s and not r
    return scores


def dialogue(rows, directory, arm, modal=None):
    if modal is None:
        reply = responses(directory/f"{arm}.bin")
        log = iter_unpack("<4I", (directory/f"{arm}.trace").read_bytes())
    history = arm if arm in HISTORIES else "full"
    totals, turns, lengths, f_scores = Counter(), [], Counter(), []
    first = []
    for story, row in enumerate(rows):
        m = Evidence(row["story"])
        past = previous = None
        success, events = [], []
        gold = row["answers"]["input_text"]
        assert gold
        for j, (q, a, target) in enumerate(zip(row["questions"], gold, evidence(row), strict=True)):
            if modal is None:
                words = sequence(next(reply))
                at, offered, used, changed = next(log)
                selected, _ = m.prompt(build.tokens(q), history)
                assert at == selected and offered >= used >= changed
                m.reply(words)
                totals["member_choices"] += offered
                totals["turns_with_choice"] += offered > 0
                totals["broad_draws"] += used
                totals["replaced"] += changed
                totals["turns_replaced"] += changed > 0
            else:
                at, words = ABSENT, modal.split()
            pred, ref = normalize(" ".join(words)), normalize(a)
            hit, found = pred == ref, at == target
            score = f1(pred, ref)
            f_scores.append(score)
            turns.append((words, at, hit, found))
            success.append((hit, ref not in SHORT))
            totals["turns"] += 1
            totals["exact"] += hit
            totals["later"] += j > 0
            totals["later_exact"] += j > 0 and hit
            totals["content"] += ref not in SHORT
            totals["content_exact"] += ref not in SHORT and hit
            totals["later_content_exact"] += j > 0 and ref not in SHORT and hit
            totals["empty"] += not words
            totals["empty_normalized"] += not pred
            totals["role_marker"] += bool({"@Q", "@A"}.intersection(words))
            totals["consecutive_repeat"] += any(x == y for x, y in zip(words, words[1:]))
            totals["same_reply_as_last"] += words == previous
            totals["literal_match"] += words == build.tokens(a)
            totals["units"] += len(words)
            totals["longest_reply"] = max(totals["longest_reply"], len(words))
            totals["no_sentence"] += at == ABSENT
            totals["annotated"] += target is not None
            totals["evidence"] += found
            totals["exact_with_evidence"] += found and hit
            totals["content_with_evidence"] += found and ref not in SHORT
            totals["content_exact_with_evidence"] += found and ref not in SHORT and hit
            if target is not None and past is not None:
                key = "changed" if target != past else "same"
                totals[key+"_target"] += 1
                totals[key+"_found"] += found
                totals[key+"_exact"] += hit
            if not story:
                events.append([len(words), int(hit), int(found), int("@Q" in words or "@A" in words)])
            previous, past = words, target
        if not story:
            first = events
        totals["complete"] += all(x for x, _ in success)
        totals["conversations"] += 1
        for hit, group in groupby(success, key=lambda z: z[0]):
            if hit:
                run = list(group)
                lengths[len(run)] += 1
                totals["three_including_content"] += len(run) >= 3 and any(y for _, y in run)
    if modal is None:
        assert next(log, None) is next(reply, None) is None
        totals["end"] = len(turns)
    assert totals["turns"] == len(turns)
    return dict(**totals, f1=fsum(f_scores)/len(turns), longest=max(lengths, default=0),
                exact_runs=lengths, first=first), turns


def dialogue_scores(b, out, rows):
    modal, count = mode(b)
    baseline, _ = dialogue(rows, None, "modal", modal)
    result = dict(modal=dict(answer=modal, training=count, scores=baseline), seeds={})
    for seed in SEEDS:
        scores, traces = {}, {}
        for arm in COQA:
            scores[arm], traces[arm] = dialogue(rows, out/"free"/f"coqa-{seed}", arm)
        i = 0
        for row in rows:
            assert len({traces[a][i][1] for a in COQA if a != "bare"}) == 1
            assert traces["reverse"][i] == traces["questions"][i] == traces["reset"][i]
            i += len(row["questions"])
        assert i == load(out/"responses.json")["turns"]
        vs = {a: compare(traces["reverse"], traces[a]) for a in COQA if a != "reverse"}
        for a, c in vs.items():
            assert c["exact_gained"]-c["exact_lost"] == scores["reverse"]["exact"]-scores[a]["exact"]
        result["seeds"][seed] = dict(scores=scores, reverse_vs=vs)
    return result


def wiki_data(b):
    rows = scoring.records(b/"wikitext2/dataset", "validation")
    prompts, cuts = [], []
    for raw in rows:
        text = parts(raw)
        spans = list(re.finditer(rb"\S+", raw))
        cut = len(text)+1
        if len(spans) > 8:
            q = raw[:spans[7].end()]
            cut = len(parts(q))
            assert cut == 9 and text[:cut] == parts(q)
            prompts.append((text[:cut], text[cut:], not q.lstrip().startswith(b"=")))
        cuts.append((cut, len(text)+1))
    assert len(prompts) == 1893 and sum(b for _, _, b in prompts) == 1730
    return prompts, cuts


def wiki_scores(b, out, prompts):
    words = load(build.tape(b)/"vocab.json")
    ids = {w: i for i, w in enumerate(words)}

    def lexical(q, text):
        return topic.summarise([ids.get(w, ABSENT) for w in q], [ids.get(w, ABSENT) for w in text], words)

    true = [lexical(q, text) for q, text, _ in prompts]
    result = dict(references=topic.totals([x for x in true if x]), seeds={})
    for seed in SEEDS:
        scores = result["seeds"][seed] = {}
        for kind in WIKI:
            d = out/"free"/f"{kind}-{seed}"
            scores[kind] = {}
            for arm in RULES:
                trace = iter_unpack("<4I", (d/f"{arm}.trace").read_bytes())
                counts, items = Counter(), []
                for seq, (q, target, body), log in zip(responses(d/f"{arm}.bin"), prompts, trace, strict=True):
                    y = sequence(seq)
                    counts["end"] += 1
                    counts["empty"] += not y
                    counts["exact"] += y == target
                    counts["body_exact"] += body and y == target
                    counts["first_correct"] += bool(y) and y[0] == target[0]
                    counts["units"] += len(y)
                    counts["member_choices"] += log[1]
                    counts["broad_draws"] += log[2]
                    counts["replaced"] += log[3]
                    counts["turns_replaced"] += log[3] > 0
                    counts["longest"] = max(counts["longest"], len(y))
                    item = lexical(q, y)
                    if item:
                        items.append(item)
                scores[kind][arm] = dict(**counts, topic=topic.totals(items))
    return result


def losses(groups):
    # Columns: original, half, reverse, forward, base share, timing share.
    data = [v for g in groups for v in g]
    assert all(0 < p <= 1 for v in data for p in v[:4])
    assert all(len(set(v[:4])) == 1 for v in data if v[4] == 0)
    hits = [v for v in data if v[4]]
    for o, h, r, f, u, g in hits:
        assert 0 < u <= 1 and 0 < g <= 1
        assert isclose(r+f, 2*h, rel_tol=1e-12)
        assert isclose(r, o+(1+u-g)*(h-o), rel_tol=1e-10)
    bits = {name: fsum(-log2(v[i]) for v in data) for i, name in enumerate(RULES)}
    comparisons = {}
    for i, name in enumerate(RULES):
        if name == "reverse":
            continue
        gain = [fsum(log2(v[2]/v[i]) for v in group) for group in groups]
        assert abs(fsum(gain)-(bits[name]-bits["reverse"])) < 1e-7
        comparisons[name] = dict(saved=fsum(gain), better=sum(x > 0 for x in gain),
                                 worse=sum(x < 0 for x in gain), tied=gain.count(0.),
                                 increased=sum(v[2] > v[i] for v in data),
                                 decreased=sum(v[2] < v[i] for v in data))
    # Post-outcome attribution only. Infer the constant blend's all-route
    # probability by linear interpolation at the same prefix.
    matched = {}
    if hits:
        for i, sign in ((2, -1), (3, 1)):
            share = fsum((1+sign*(v[5]-v[4]))/2 for v in hits)/len(hits)
            saved = fsum(log2(v[i]/(v[0]+2*share*(v[1]-v[0]))) for v in hits)
            matched[RULES[i]] = dict(mean_share=share, saved_vs_mean=saved)
    return dict(units=len(data), member_hits=len(hits), groups=len(groups), bits=bits,
                bits_per_unit={k: v/len(data) for k, v in bits.items()},
                reverse_vs=comparisons, matched=matched)


def conditional(out, rows, cuts):
    d = out/"observed"
    wiki = iter_unpack("<6d", (d/"wiki.probs").read_bytes())
    groups = []
    for start, end in cuts:
        row = [next(wiki) for _ in range(end)]
        assert not row[-1][4]
        if start < end:
            groups.append(row[start:])
    assert next(wiki, None) is None and sum(map(len, groups)) == 199154
    result = dict(wiki=losses(groups), coqa={})
    for history in HISTORIES:
        probs = iter_unpack("<6d", (d/f"{history}.probs").read_bytes())
        lines = iter(memoryview((d/f"{history}.lines").read_bytes()).cast("I"))
        groups, first = [], []
        for row in rows:
            m = Evidence(row["story"])
            group = []
            for q, a in zip(row["questions"], row["answers"]["input_text"], strict=True):
                assert m.prompt(build.tokens(q), history)[0] == next(lines)
                answer = build.tokens(a)
                steps = [next(probs) for _ in range(len(answer)+1)]
                assert not steps[-1][4]
                first.append(steps[0])
                group.extend(steps)
                m.reply(answer)
            groups.append(group)
        assert next(probs, None) is next(lines, None) is None
        result["coqa"][history] = dict(**losses(groups), first_hits=sum(bool(v[4]) for v in first),
                                      first_changed=sum(v[2] != v[0] for v in first))
    return result


def measure(b, out, dest):
    receipt = recorded(b, out)
    rows = build.dataset(b, "validation")
    prompts, cuts = wiki_data(b)
    coqa = dialogue_scores(b, out, rows)
    wiki = wiki_scores(b, out, prompts)
    obs = conditional(out, rows, cuts)
    assert recorded(b, out) == receipt
    result = dict(frozen=digest(out/"frozen.json"), responses=digest(out/"responses.json"),
                  observations=receipt, audit=load(out/"audit.json"), training=load(out/"training.json"),
                  inputs=load(out/"frozen.json"), conditional=obs, wiki=wiki, coqa=coqa)
    save(dest, result)
    print("Receipt:", digest(dest))
    print("Primary:", coqa["seeds"][1]["scores"]["reverse"])
    print("Comparisons:", coqa["seeds"][1]["reverse_vs"])
    print("Modal:", coqa["modal"])
    print("Conditional:", obs["coqa"]["full"], obs["wiki"])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB metrics.py BUILD_ROOT RUN NEW_RECEIPT")
    measure(*map(Path, sys.argv[1:]))
