"""A fitted, finite, autoregressive word model. No model runtime or device."""
from collections import Counter
from fractions import Fraction
from itertools import permutations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pulse import Circuit, bits, number, ones, planes, unpack

WORDS = ("red", "blue", "lights", "flash", "glow", "sometimes")
END, START = 0, 7
MASKS = (0, 1, 2, 4)
# At most 18 training transitions, hence at most 153 conflicting pairs.
WIDTH, COST = 5, 8
ROW = 8 * WIDTH
TABLE = 16 * ROW


def split(word, length):
    assert len(word) % length == 0
    return [word[i:i+length] for i in range(0, len(word), length)]


def feature(c, mask, word):
    # mask is one-hot or zero, so at most one input to the XOR is live.
    a, b, d = (c.AND(i, j) for i, j in zip(mask, word))
    return c.XOR(c.XOR(a, b), d)


def matches(c, pins):
    flags = [1]
    for pin in pins:
        inv = c.NOT(pin)
        flags = [c.AND(f, v) for v in (inv, pin) for f in flags]
    return flags


def read_row(c, table, key):
    rows = split(table, ROW)
    for flag in key:
        rows = [c.select(flag, b, a) for a, b in zip(rows[::2], rows[1::2])]
    assert len(rows) == 1
    return split(rows[0], WIDTH)


def update():
    """Teacher-forced step: count this transition and conflicts with earlier ones."""
    c = Circuit(TABLE + COST + 12)
    counts = split(c.pins[:TABLE], WIDTH)
    loss = c.pins[TABLE:TABLE+COST]
    mask, earlier, last, target = split(c.pins[TABLE+COST:], 3)
    key = last + (feature(c, mask, earlier),)
    out = []
    for hit, old in zip(matches(c, target + key), counts):
        for digit in old:
            out.append(c.XOR(hit, digit))
            hit = c.AND(hit, digit)
    row = read_row(c, c.pins[:TABLE], key)
    others = [c.select(hit, (0,)*WIDTH, x) for hit, x in zip(matches(c, target), row)]
    while len(others) > 1:
        others = [c.add(a, b) for a, b in zip(others[::2], others[1::2])]
    c.outputs = tuple(out) + c.add(loss, others[0] + (0,)*(COST-WIDTH))
    return c


def selector():
    """Prefer the first candidate when two losses tie."""
    c = Circuit(COST * len(MASKS))
    values = split(c.pins, COST)
    best, mask = values[0], bits(0, 3)
    for x, m in zip(values[1:], MASKS[1:]):
        take = c.greater(best, x)
        mask = c.select(take, bits(m, 3), mask)
        best = c.select(take, x, best)
    c.outputs = mask
    return c


def decoder():
    """Choose the low/high tied maximum. Return weights, next context and stop."""
    c = Circuit(TABLE + 8)
    mask, key, draw = c.pins[TABLE:TABLE+3], c.pins[-5:-1], c.pins[-1]
    row = read_row(c, c.pins[:TABLE], key)
    candidates = [(w, bits(i, 3)) for i, w in enumerate(row)]
    while len(candidates) > 1:
        paired = []
        for (a, i), (b, j) in zip(candidates[::2], candidates[1::2]):
            take = c.greater(b, a, tie=draw)
            paired.append((c.select(take, b, a), c.select(take, j, i)))
        candidates = paired
    (_, word), = candidates
    flag = feature(c, mask, key[:3])
    end = c.AND(c.AND(c.NOT(word[0]), c.NOT(word[1])), c.NOT(word[2]))
    c.outputs = sum(row, ()) + word + (flag, end)
    return c


def corpus(reverse, gap):
    verbs = ("glow", "flash") if reverse else ("flash", "glow")
    if gap:
        return tuple(f"{a} lights sometimes {v}" for a, v in zip(WORDS, verbs))
    return tuple(f"{a} lights {v}{s}" for a, v in zip(WORDS, verbs) for s in ("", " sometimes"))


def encode(words, sentences):
    """Host codec. One example per observed next word, including natural end."""
    examples = []
    for sentence in sentences:
        ids = (0, START, *(words.index(w)+1 for w in sentence.split()), END)
        examples.extend(zip(ids, ids[1:], ids[2:]))
    if not 0 < len(examples) <= 18:
        raise ValueError("outside the training counter contract")
    return examples


def reference(examples, mask):
    """Direct comparisons of pairs, independent of the counter update circuit."""
    history, table, costs = [], Counter(), []
    for before, last, word in examples:
        key = last + (8 if mask & before else 0)
        conflicts = sum(k == key and w != word for k, w in history)
        costs.append((costs[-1] if costs else 0) + conflicts)
        history.append((key, word))
        table[8*key + word] += 1
    return table, costs


def train(c, examples, masks):
    """Apply the same gates to each independent corpus in a separate lane."""
    n = len(examples)
    assert len(masks) == n and len(set(map(len, examples))) == 1
    refs = [reference(xs, m) for xs, m in zip(examples, masks)]
    state = (0,)*(TABLE+COST)
    mask = planes(masks, 3)
    for t, rows in enumerate(zip(*examples)):
        inputs = sum((planes(col, 3) for col in zip(*rows)), ())
        state = c.run(state + mask + inputs, ones(n))
        assert unpack(state[TABLE:], n) == tuple(scores[t] for _, scores in refs)
    for j, field in enumerate(split(state[:TABLE], WIDTH)):
        assert unpack(field, n) == tuple(table[j] for table, _ in refs)
    return state, [table for table, _ in refs]


def transition_table(c, bank, masks, refs):
    """Exhaust the 16 possible decoder states and both incoming draw values."""
    n = len(masks)
    high = ones(n)
    models = [{} for _ in range(n)]
    for key in range(16):
        pins = bank[:TABLE] + planes(masks, 3) + planes([key]*n, 4)
        outputs = [c.run(pins + (draw,), high) for draw in (0, high)]
        assert outputs[0][:ROW] == outputs[1][:ROW]
        counts = [unpack(x, n) for x in split(outputs[0][:ROW], WIDTH)]
        replies = [unpack(x[ROW:], n) for x in outputs]
        for lane, (weights, low, upper) in enumerate(zip(zip(*counts), *replies)):
            assert weights == tuple(refs[lane][8*key + j] for j in range(8))
            total = sum(weights)
            if total == 0:
                continue  # No distribution: never turn a missing row into an end.
            next_states = []
            for reply in (low, upper):
                word, flag, end = reply & 7, (reply >> 3) & 1, reply >> 4
                assert flag == int(bool(key & masks[lane])) and end == int(word == END)
                next_states.append(None if end else word + 8*flag)
            assert low & 7 == weights.index(max(weights))
            chosen = Counter((low & 7, upper & 7))
            # The binary sampler is exact ONLY for the declared distributions.
            if any(2*w != total*chosen[i] for i, w in enumerate(weights)):
                raise ValueError("one fair bit cannot sample this row by breaking ties")
            models[lane][key] = tuple(next_states)
    return models


def generate(model, words, prompt=None):
    """Follow only returned state IDs until end. Enumerate every stochastic branch."""
    dist = Counter()

    def visit(key, prefix, mass, path):
        if key is None:
            dist[" ".join(prefix)] += mass
            return
        if key in path:
            raise ValueError("reachable cycle: finite completion proof failed")
        if key not in model:
            raise ValueError("unseen context")
        paths = model[key]
        if prompt is not None:  # Force only the user-supplied color, then greedy.
            if not prefix:
                paths = tuple(k for k in paths if k is not None and k & 7 == words.index(prompt)+1)
                if not paths:
                    raise ValueError("unsupported prompt")
            paths = paths[:1]
        for child in set(paths):
            addition = () if child is None else (words[(child & 7)-1],)
            visit(child, prefix + addition, mass * paths.count(child) / len(paths), path | {key})

    visit(START, (), Fraction(1), set())
    assert sum(dist.values()) == 1
    return dist


def summarize(models, refs, masks, cases):
    valid = Fraction(0)
    exact = hits = both = identical = 0
    sizes = Counter()
    for i, ((words, texts), model) in enumerate(zip(cases, models)):
        sample = generate(model, words)
        expected = {s: Fraction(n, len(texts)) for s, n in Counter(texts).items()}
        exact += sample == expected
        valid += sum(p for s, p in sample.items() if s in expected)
        for s, p in sample.items():
            sizes[len(s.split())] += p
        greedy = [next(iter(generate(model, words, color))) for color in WORDS[:2]]
        good = sum(s in expected for s in greedy)
        hits += good
        both += good == 2
        if i % 2:
            identical += masks[i] == masks[i-1] and refs[i] == refs[i-1]
        if i == 0:
            example = dict(greedy=greedy, probabilities={s:str(p) for s, p in sample.items()})
    n = len(cases)
    return dict(fits=n, same_parameters_on_verb_swap=identical,
                masks=Counter(masks), exact_distributions=exact, example=example,
                mass_in_language=str(valid/n), greedy_supported=hits, greedy_pairs=both,
                words_before_end={k:str(p/n) for k, p in sizes.items()})


def panel(train_step, choose, decode, gap):
    cases = [(ws, corpus(reverse, gap)) for ws in permutations(WORDS) for reverse in (False, True)]
    examples = [encode(*case) for case in cases]
    n = len(cases)
    runs = [train(train_step, examples, (mask,)*n) for mask in MASKS]
    scores = sum((state[TABLE:] for state, _ in runs), ())
    chosen = unpack(choose.run(scores, ones(n)), n)
    for i, xs in enumerate(examples):
        assert chosen[i] == min(MASKS, key=lambda m: reference(xs, m)[1][-1])
    result = {}
    for label, masks, (bank, refs) in (("last", (0,)*n, runs[0]),
                                      ("low_bit", (1,)*n, runs[1]),
                                      ("selected", chosen, train(train_step, examples, chosen))):
        result[label] = summarize(transition_table(decode, bank, masks, refs), refs, masks, cases)
    return result


def literal_example(step, choose, decode):
    """Complete scalar run: all candidate updates, selection, then greedy to end."""
    examples = encode(WORDS, corpus(False, False))
    banks = {}
    for m in MASKS:
        state = (0,)*(TABLE+COST)
        for row in examples:
            state = step.literal(state + bits(m, 3) + sum((bits(v, 3) for v in row), ()))
        banks[m] = state
    mask = choose.literal(sum((s[TABLE:] for s in banks.values()), ()))
    bank = banks[number(mask)][:TABLE]
    key, visited, ids = START, set(), []
    while key not in visited:
        visited.add(key)
        output = decode.literal(bank + mask + bits(key, 4) + (0,))
        assert any(output[:ROW])
        key = number(output[ROW:-1])
        ids.append(key & 7)
        if output[-1]:
            assert ids[-1] == END
            return dict(mask=number(mask), ids=ids, updates=len(examples)*len(MASKS),
                        text=" ".join(WORDS[i-1] for i in ids[:-1]))
    raise ValueError("cycle in scalar example")


def analyze():
    fit, choose, decode = update(), selector(), decoder()
    return dict(circuits={s:c.size() for s, c in
                          (("update", fit), ("select", choose), ("decode", decode))},
                literal=literal_example(fit, choose, decode),
                short=panel(fit, choose, decode, False),
                gap=panel(fit, choose, decode, True))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("verification requires assertions")
    print(json.dumps(analyze(), sort_keys=True, indent=2))
