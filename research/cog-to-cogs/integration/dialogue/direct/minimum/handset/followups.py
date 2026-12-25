"""Attribute differences between the two observed sentence rankings on follow-ups."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace import sentences
from attention import Evidence, checkpoint
from prefix import ABSENT, build, digest, load, normalize, replies, save
from recount import HERE, receipt

# The compact checkpoint has no other nonzero attention fields.
GROUPS = {"current": {1, 6, 8, 9, 13}, "first_only": {2, 14, 16, 18},
          "turn_distance": {24}, "lexical": {10}, "question_evidence": {11}}
GROUP = {field: name for name, fields in GROUPS.items() for field in fields}


def ranking(mem, q, turn, prior, mode, stream, weights, active):
    lexical = mem.prompt(q, mode)[0]
    scores, contributions = [], []
    for options in sentences(mem, q, turn, prior, lexical):
        parts = Counter()
        for key in options:
            if key in weights:
                active.add(key)
                parts[GROUP[key[0]]] += weights[key]
        scores.append(sum(parts.values()))
        contributions.append(parts)
    reply = next(stream)
    assert scores.index(max(scores)) == reply[0]
    mem.reply(reply[4])
    return reply, contributions


def followups(b, out, results, traces):
    parent, proof = load(results), load(traces)
    assert parent["receipt"] == receipt(b, out) and proof["parent"] == digest(results)
    assert proof["sources"][str((HERE/"trace.py").relative_to(build.ROOT))] == digest(HERE/"trace.py")
    logs = out/"logs"
    weights = checkpoint(logs/"compact.model")[-1]
    gated = {k for k in weights if GROUP[k[0]] == "first_only"}
    assert all((y if field == 2 else x) == 0 for field, x, y in gated)
    reset, normal = (replies(logs/f"compact-{mode}.bin") for mode in ("reset", "normal"))
    active = {k: set() for k in ("first", "normal", "reset")}
    counts, shifts, examples = Counter(), {}, []
    witness, = load(HERE.parent/"results.json")["witness"]["examples"]
    for i, row in enumerate(build.dataset(b, "validation"), 1):
        a, z = Evidence(row["story"]), Evidence(row["story"])
        prior = ABSENT
        for t, (question, text) in enumerate(zip(row["questions"], row["answers"]["input_text"], strict=True)):
            q = build.tokens(question)
            r, before = ranking(a, q, 0, ABSENT, "reset", reset, weights, active["reset"])
            n, after = ranking(z, q, t, prior, "full", normal, weights, active["normal" if t else "first"])
            prior = n[0]
            x, y = r[0], n[0]
            if x == y:
                assert r == n
            hit = normalize(r[4][0]) == normalize(text)
            got = normalize(n[4][0]) == normalize(text)
            if not t:
                assert r == n and before == after
                counts["first"] += 1
                counts["first_exact"] += hit
                continue
            counts["followups"] += 1
            counts["changed_sentence"] += x != y
            counts["changed_word"] += r[4] != n[4]
            counts["both_correct"] += hit and got
            if x == y:
                continue
            # Positive margins favor the reset winner x over the normal winner y.
            original = {k: before[x][k]-before[y][k] for k in GROUPS}
            final = {k: after[x][k]-after[y][k] for k in GROUPS}
            delta = {k: original[k]-final[k] for k in GROUPS}
            assert not delta["current"] and not final["first_only"]
            assert (sum(original.values()), -x) > (0, -y)
            assert (sum(final.values()), -x) < (0, -y)
            outcome = "lost" if hit and not got else "gained" if got and not hit else "unchanged_score"
            counts[outcome] += 1
            group = shifts.setdefault(outcome, {k: Counter() for k in GROUPS})
            for k, value in delta.items():
                group[k]["toward_normal" if value > 0 else "toward_reset" if value < 0 else "zero"] += 1
            if i == witness["story"] and t+1 in witness["turns"]:
                examples.append(dict(turn=t+1, reset_sentence=x+1, normal_sentence=y+1,
                                     reset_margin=original, normal_margin=final, score=outcome))
    assert next(reset, None) is None and next(normal, None) is None
    assert active["reset"] == active["first"] == set(weights)
    assert active["normal"] == set(weights)-gated
    assert counts["followups"] == 7483 and counts["first"] == 500
    for mode, key in (("normal", "gained"), ("reset", "lost")):
        assert counts["first_exact"]+counts["both_correct"]+counts[key] == proof["results"][mode]["exact"]
    return dict(trace=digest(traces), source=digest(Path(__file__)), counts=counts, shifts=shifts,
                examples=examples, active={k: len(v) for k, v in active.items()}, first_only=sorted(gated))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 6:
        sys.exit("python -IB followups.py BUILD_ROOT CAPTURE RESULT TRACE NEW_FILE")
    root, folder, results, traces, dest = [Path(p).resolve() for p in sys.argv[1:]]
    data = followups(root, folder, results, traces)
    save(dest, data)
    print(data["counts"], data["examples"], digest(dest))
