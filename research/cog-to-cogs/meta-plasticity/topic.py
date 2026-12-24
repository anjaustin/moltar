"""Measure whether a continuation stays on the prompt's subject.

The yardstick is real text. For every eight-unit prompt, count how many
distinct words of the prompt reappear among the first words of its true
continuation. Do the same for each free response. Repeating one word
cannot raise the count, because reused words are counted once. Two signs
of degenerate text are reported beside it: immediate repeats and the
number of distinct words. This is a lexical proxy. It does not test
meaning, and independent adjudication remains outstanding.

    python -IB topic.py TAPE_DIR EVAL_DIR NEW_RECEIPT
"""
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"plasticity"), str(HERE)]
from stream import digest, load, save
from gap import ABSENT, responses, rows

ARMS = ("learned", "pooled-only", "address-only", "blank")
WORDS = 30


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
    result = {"true continuation": totals([r for r in (summarise(p, text[i][len(p):], words) for p, i in zip(prompts, starts)) if r])}
    for arm in ARMS:
        generated = [summarise(prompt, emitted, words) for (_, emitted), prompt in zip(responses(evals/f"{arm}-free.bin"), prompts)]
        result[arm] = totals([g for g in generated if g])
    save(out, dict(measurements=result, words=WORDS, reader=digest(Path(__file__)), common=digest(HERE/"gap.py"),
                   validation=digest(evals/"validation.json")))
    for name, t in result.items():
        print(f"{name:18} prompts {t['prompts']:5} | distinct words {t['mean_distinct_words']:5} | prompt words reused "
              f"{t['mean_prompt_words_reused']:4} | reuse share {t['reused_share_of_distinct_words']:6.1%} | "
              f"reusing at least one {t['responses_reusing_at_least_one']:6.1%} | immediate repeats {t['immediate_repeat_share']:6.1%}")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB topic.py TAPE_DIR EVAL_DIR NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
