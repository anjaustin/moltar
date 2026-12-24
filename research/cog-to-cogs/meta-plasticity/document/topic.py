"""Measure whether a continuation stays on the prompt's subject.

The yardstick is real text. For every eight-unit prompt, count how many
distinct words of the prompt reappear among the first 30 words of its true
continuation. Do the same for each free response. Repeating one word cannot
raise the count, because reused words are counted once. Two signs of
degenerate text are reported beside it: immediate repeats and the number
of distinct words. This is a lexical proxy, not a test of meaning.

    python -IB topic.py TAPE_DIR EVAL_DIR NEW_RECEIPT
"""
from collections import Counter
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
META = HERE.parent
sys.path[:0] = [str(META.parent/"plasticity"), str(META), str(HERE)]
from stream import digest, load, save

ARMS = ("document", "document-class", "document-prefix", "learned", "pooled-only", "blank")
WORDS = 30
ABSENT = 2**32-1


def rows(path):
    row = []
    for x in memoryview(Path(path).read_bytes()).cast("I"):
        if x:
            row.append(x)
        else:
            yield row
            row = []


def responses(path):
    data = Path(path).read_bytes()
    pos = 0
    while pos < len(data):
        status, entry, n = struct.unpack_from("<IQQ", data, pos)
        pos += 20
        yield status, list(struct.unpack_from(f"<{n}I", data, pos))
        pos += 4*n


def is_word(unit, words):
    return unit != ABSENT and unit < len(words) and words[unit] is not None and any(c.isalpha() for c in words[unit])


def summarise(prompt, continuation, words):
    """Reuse of distinct prompt words among the first WORDS words of a continuation."""
    subject = {u for u in prompt if is_word(u, words)}
    tokens = [u for u in continuation if is_word(u, words)][:WORDS]
    if not subject or not tokens:
        return None
    return dict(distinct=len(set(tokens)), reused=len(set(tokens) & subject),
                repeats=sum(a == b for a, b in zip(tokens, tokens[1:])), opportunities=len(tokens)-1)


def totals(items):
    c = Counter()
    for item in items:
        for k, v in item.items():
            c[k] += v
    n = len(items)
    return dict(prompts=n, mean_distinct_words=round(c["distinct"]/n, 2),
                mean_prompt_words_reused=round(c["reused"]/n, 2),
                responses_reusing_at_least_one=round(sum(i["reused"] > 0 for i in items)/n, 4),
                reused_share_of_distinct_words=round(c["reused"]/c["distinct"], 4),
                immediate_repeat_share=round(c["repeats"]/c["opportunities"], 4) if c["opportunities"] else None)


def paired(generated, a, b):
    items = [(x, y) for x, y in zip(generated[a], generated[b]) if x and y]
    n = len(items)
    return dict(common_prompts=n,
                document_reuses_more=sum(x["reused"] > y["reused"] for x, y in items),
                equal_reused=sum(x["reused"] == y["reused"] for x, y in items),
                document_reuses_fewer=sum(x["reused"] < y["reused"] for x, y in items),
                mean_reused_difference=round(sum(x["reused"]-y["reused"] for x, y in items)/n, 3),
                mean_distinct_difference=round(sum(x["distinct"]-y["distinct"] for x, y in items)/n, 3))


def main(tape, evals, out):
    words = load(tape/"vocab.json")
    prompts = list(rows(evals/"free.bin"))
    text = list(rows(evals/"forced.bin"))
    starts = []
    for prompt in prompts:
        index = starts[-1]+1 if starts else 0
        while text[index][:len(prompt)] != prompt:
            index += 1
        starts.append(index)
    result = {"true continuation": totals([
        r for r in (summarise(p, text[i][len(p):], words) for p, i in zip(prompts, starts)) if r])}
    generated = {}
    for arm in ARMS:
        generated[arm] = [summarise(prompt, emitted, words)
                          for (_, emitted), prompt in zip(responses(evals/f"{arm}-free.bin"), prompts)]
        result[arm] = totals([g for g in generated[arm] if g])
    comparisons = {f"{a} minus {b}": paired(generated, a, b)
                   for a, b in (("document", "learned"), ("document-class", "pooled-only"))}
    save(out, dict(measurements=result, comparisons=comparisons, words=WORDS,
                   reader=digest(Path(__file__)), common=digest(META/"gap.py"),
                   validation=digest(evals/"validation.json")))
    for name, t in result.items():
        print(f"{name:18} prompts {t['prompts']:5} | distinct words {t['mean_distinct_words']:5} | prompt words reused "
              f"{t['mean_prompt_words_reused']:4} | reuse share {t['reused_share_of_distinct_words']:6.1%} | "
              f"reusing at least one {t['responses_reusing_at_least_one']:6.1%} | immediate repeats "
              f"{t['immediate_repeat_share']:6.1%}")
    print("Comparisons", comparisons)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB topic.py TAPE_DIR EVAL_DIR NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
