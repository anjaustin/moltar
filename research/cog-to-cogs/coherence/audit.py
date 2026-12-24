"""Read the frozen WikiText training commitments, validation prefixes and free runs.

    python -IB audit.py build/cog-to-cogs NEW_RECEIPT

All comparisons are retrospective. Nothing here proposes a word to the fabric.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import isclose
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
GEN = HERE.parent/"probability"
sys.path.insert(0, str(GEN))
from replay import Reader, Sequence, probability, route
from observe import MEM, SEEDS, batches, check, inputs
from fit import block, digest, load, save, scoring, topic
from record import ABSENT, parts, read


def summary(values):
    v = sorted(values)
    n = len(v)
    return dict(n=n, minimum=v[0], maximum=v[-1], total=sum(v),
                middle=v[(n-1)//2:n//2+1])


def cut(raw):
    spans = list(re.finditer(rb"\S+", raw))
    if len(spans) > 8:
        return len(parts(raw[:spans[7].end()]))


def training(tape, gen, docs, raw_rows, words):
    """Inventory the evidence that existed BEFORE each recorded commitment."""
    log = memoryview((gen/"one/routes.bin").read_bytes()).cast("I")
    k = events = edges = 0
    known = set()
    successors = [set() for _ in words]
    cues = [Counter() for _ in words]  # input -> counts of earlier distinct cues
    letters = {u for u in range(len(words)) if topic.is_word(u, words)}
    classes, coverage = Counter(), Counter()
    choices = []
    for row, raw in zip(topic.rows(tape/"train.bin"), raw_rows, strict=True):
        assert [words[t] for t in row] == parts(raw)
        start = cut(raw)
        prompt = set(row[:start]) if start else set()
        prior, recent = set(), {}
        x, fresh = 0, False
        for j, y in enumerate([*row, 0]):
            # The original log stores the corpus route, then the single route.
            assert log[k+1] == 0
            k += 2 + 6*log[k]
            count = log[k]
            assert log[k+1] == 0
            k += 2 + 6*count
            events += 1
            if edges:
                d, node, n, key, _, _ = log[k-6:k]
                assert count and d == node == 0 and n == edges
            if not y:
                break
            if x in known and y in known and y not in prior and y not in successors[x]:
                # Every candidate in this set gives pass at every earlier offer
                # and take at corpus depth zero. END is outside the set.
                assert key == (edges.bit_length() << 6 | (len(known)+1).bit_length() << 12 | fresh << 19)
                seen = successors[x]
                covered = len(seen) - (0 in seen) + sum(u in known and u not in seen for u in prior)
                choices.append(len(known)-covered)
                classes[key] += 1
                if start and j >= start:
                    # y is new to the row, so cues[y] has only earlier rows.
                    active = {u for u in prompt if u != x and u in cues[y]}
                    coverage["positions"] += 1
                    coverage["any_cue"] += bool(active)
                    coverage["letter_cue"] += bool(active & letters)
            cues[y].update(recent.keys())
            recent.pop(y, None)
            recent[y] = None
            if len(recent) > 16:
                del recent[next(iter(recent))]
            x, fresh = y, y not in prior
            prior.add(y)
        known.update(row)
        for x, y in zip([0, *row], [*row, 0], strict=True):
            edges += y not in successors[x]
            successors[x].add(y)
    assert k == len(log) and len(known) == len(words)-1 and min(choices) >= 1
    del log
    # Verify the occurrence counts against EVERY key of the frozen MEM.
    path = docs/"run"/MEM/"document.bin"
    with path.open("rb") as f:
        keys, values = block(f, 2), block(f, 4)
    n = sum(map(len, cues))
    assert len(keys) == 2*(n+1) and len(values) == 4*(n+1)
    for i, (u, y) in enumerate(struct.iter_unpack("<II", keys[2:]), 1):
        assert cues[y][u] == values[4*i+3] > 0
    return successors, cues, dict(events=events, edges=edges, document=digest(path),
                                  checked_addresses=n, base_classes=classes,
                                  equal_gate_credit=summary(choices), after_cut=coverage)


@dataclass
class Site:
    row: int
    pos: int
    start: int
    x: int
    y: int
    peer: bool
    prior: frozenset
    prompt: frozenset
    p: float


def direct(tree, history, offset, y, counts):
    """An address of depth d reaches the prompt iff d > units since the cut."""
    path = list(tree.path(history, tree.types))
    counts["introductions"] += 1
    counts["spans_prompt"] += len(path) > offset
    counts["supports_from_prompt"] += any(tree.counts(node)[y] for node in path[offset:])


def references(rows, out, reader, successors, receipt):
    prompts = iter(topic.rows(out/"free.bin"))
    cases, sites = [], []
    later = Counter()
    with (out/"single-forced.bin").open("rb") as f:
        for i, (raw, recorded) in enumerate(zip(rows, topic.rows(out/"forced.bin"), strict=True), 1):
            units = [reader.ids.get(w, w) for w in parts(raw)]
            assert recorded == [u if isinstance(u, int) else ABSENT for u in units]
            start = cut(raw)
            if start:
                assert next(prompts) == recorded[:start]
                cases.append((units[:start], units[start:]))
            h = Sequence()
            for j, y in enumerate([*units, 0]):
                read(f)
                p, = struct.unpack("<d", f.read(8))
                if start and j >= start and y and y not in h.positions:
                    if j > start:
                        direct(reader.words, h.units, j-start, y, later)
                    x = h.units[-1]
                    if isinstance(x, int) and isinstance(y, int) and y not in successors[x]:
                        prompt = frozenset(recorded[:start]) - {x, ABSENT}
                        sites.append(Site(i, j, start, x, y, not h.ends, frozenset(h.positions), prompt, p))
                if y:
                    h.append(y)
        assert not f.read(1) and next(prompts, None) is None
    loss, trace = receipt["forced"]["loss"], receipt["unseen_pair_new_trace"]
    assert len(cases) == receipt["prompts"]
    assert later["introductions"] + sum(t[0] not in q for q, t in cases) == loss["new"]["units"]
    assert len(sites) == loss["unseen_pair_new"]["units"] and len({s.row for s in sites}) == trace["rows"]
    assert Counter(s.peer for s in sites) == {g["private_peer"]: g["positions"] for g in trace["gates"]["single"]}
    return cases, sites, later


def sampled(cases, out, reader, successors, arm, seed, expected):
    """Trace the original draws, including all literal unknown spellings."""
    later, via, first, positions = Counter(), Counter(), Counter(), Counter()
    prompts = 0
    emitted = correct = 0
    for (q, target), (steps, period) in zip(cases, batches(out/f"{arm}-{seed}.bin"), strict=True):
        assert not period and steps[-1][2] is None
        emitted += len(steps)-1
        src, _, opening = steps[0]
        hit = reader.ids.get(opening, opening) == target[0]
        correct += hit
        if src == 3:
            assert isinstance(q[-1], int)
            kind = ("unknown_target" if isinstance(target[0], str) else
                    "seen_pair" if target[0] in successors[q[-1]] else "unseen_pair")
            first[kind + ("_hit" if hit else "_miss")] += 1
        h, prior = [0, *q], set(q)
        used = False
        for j, (src, depth, w) in enumerate(steps[:-1]):
            y = reader.ids.get(w, w)
            if j and y not in prior:
                assert src in (0, 2) and (src == 0 or not depth)
                direct(reader.words, h, j, y, later)
                via["spelling" if src == 2 else "corpus_base" if not depth else
                    "prompt_suffix" if depth > j else "output_suffix"] += 1
                if depth > j:
                    used = True
                    positions[j+1] += 1
            prior.add(y)
            h.append(y)
        prompts += used
    assert correct == expected["correct_first"] and emitted == expected["emitted"]
    assert first.total() == expected["source"].get("mem", 0)
    # wrong_available_first describes the saved MEM proposals even for
    # readers that never took them. Check it only when MEM actually spoke.
    if arm == "single-handoff":
        assert first.total()-first["seen_pair_hit"] == expected["wrong_available_first"]
    assert via.total() == later["introductions"] and via["prompt_suffix"] <= later["supports_from_prompt"]
    assert positions.total() == via["prompt_suffix"]
    return dict(later=later, drawn_from=via, mem_first=first,
                prompt_suffix_by_position=positions, prompts_with_direct_draw=prompts)


def spread(sites, words, successors, cues, frequency):
    """Count candidates sharing the reference's observed features, without scoring them."""
    sources = set().union(*(s.prompt for s in sites))
    width = (len(words)+7)//8
    by_cue = {u: bytearray(width) for u in sources}
    # Invert only the positive counts queried. A zero is the complement of
    # the cue's entire support. One bit per option, even for common words.
    needed = {(u, cues[s.y][u]) for s in sites for u in s.prompt if u in cues[s.y]}
    by_count = {k: bytearray(width) for k in needed}
    base = defaultdict(int)
    for y, earlier in enumerate(cues):
        base[frequency[y]] |= 1 << y
        for u, n in earlier.items():
            if u in sources:
                by_cue[u][y//8] |= 1 << (y%8)
                if (u, n) in by_count:
                    by_count[u, n][y//8] |= 1 << (y%8)
    masks = {u: int.from_bytes(v, "little") for u, v in by_cue.items()}
    totals = {k: int.from_bytes(v, "little") for k, v in by_count.items()}
    del by_cue, by_count
    seen = {x: sum(1 << y for y in successors[x]) for x in {s.x for s in sites}}
    full = (1 << len(words))-2
    sizes, coverage = defaultdict(list), Counter()
    for s in sites:
        prefix = sum(1 << y for y in s.prior if isinstance(y, int))
        pool = full & ~(prefix | seen[s.x])
        tied = exact = exact_letters = pool
        same_base = pool & base[frequency[s.y]]
        reached = letters = 0
        for u in s.prompt:
            reached |= masks[u]
            n = cues[s.y][u]
            match = totals[u, n] if n else ~masks[u]
            if topic.is_word(u, words):
                letters |= masks[u]
                exact_letters &= match
            tied &= masks[u] if n else ~masks[u]
            exact &= match
        assert exact & same_base & (1 << s.y)
        assert exact & tied == exact and exact & exact_letters == exact
        hit = bool(reached & (1 << s.y))
        coverage["any_cue"] += hit
        coverage["letter_cue"] += bool(letters & (1 << s.y))
        coverage["unique_presence_pattern"] += tied.bit_count() == 1
        coverage["unique_count_pattern"] += exact.bit_count() == 1
        coverage["unique_letter_counts"] += exact_letters.bit_count() == 1
        coverage["unique_base_count"] += same_base.bit_count() == 1
        coverage["unique_base_and_cue_counts"] += (exact & same_base).bit_count() == 1
        coverage["after_first"] += s.pos > s.start
        coverage["after_first_with_cue"] += s.pos > s.start and hit
        for name, bits in (("eligible", pool), ("reached", reached & pool),
                           ("letter", letters & pool), ("same_presence_pattern", tied),
                           ("same_cue_counts", exact), ("same_letter_counts", exact_letters),
                           ("same_base", same_base), ("same_base_and_cue_counts", exact & same_base)):
            sizes[name].append(bits.bit_count())
    return dict(coverage=coverage, **{k: summary(v) for k, v in sizes.items()})


def distinguish(a, b, cues):
    unique = a.prompt-b.prompt
    own = {u for u in unique if u in cues[a.y] and u not in cues[b.y]}
    other = {u for u in unique if u in cues[b.y] and u not in cues[a.y]}
    return own, other


def example(a, b, rows, cues, reader):
    entries = []
    for s, other in ((a, b), (b, a)):
        prefix = parts(rows[s.row-1])[:s.pos]
        h = Sequence()
        for w in prefix:
            h.append(reader.ids.get(w, w))
        steps = list(route(list(reader.words.offers(h.units)), h, reader.gates[1], h, True))
        ps = [probability(reader.words, steps, h, y, reader.spelled(reader.vocab[y])) for y in (a.y, b.y)]
        assert isclose(ps[int(s is b)], s.p, rel_tol=1e-12)
        counts = {reader.vocab[u]: [cues[a.y][u], cues[b.y][u]]
                  for u in sorted(set.union(*distinguish(s, other, cues)))}
        entries.append(dict(row=s.row, prior_units=s.pos, prompt=" ".join(prefix[:s.start]),
                            ending=" ".join(prefix[-8:]), reference=reader.vocab[s.y],
                            probabilities=ps, odds_first_over_second=ps[0]/ps[1],
                            distinguishing_counts=counts))
    assert isclose(*(r["odds_first_over_second"] for r in entries), rel_tol=1e-12)
    return entries


def compare(sites, rows, cues, reader):
    groups = defaultdict(list)
    for s in sites:
        groups[s.x, s.peer].append(s)
    all_pairs, later = Counter(), Counter()
    involved, examples = set(), {}
    for group in groups.values():
        for a, b in combinations(group, 2):
            if a.row == b.row or a.y == b.y or a.y in b.prior or b.y in a.prior:
                continue
            involved.update(((a.row, a.pos), (b.row, b.pos)))
            l, r = distinguish(a, b, cues), distinguish(b, a, cues)
            if l[0] and r[0] and not (l[1] or r[1]):
                label = "own"
            elif l[1] and r[1] and not (l[0] or r[0]):
                label = "opposite"
            else:
                label = ("neither", "one_sided", "other_bilateral")[any(l)+any(r)]
            all_pairs[label] += 1
            if a.pos > a.start and b.pos > b.start:
                later[label] += 1
                if label in ("own", "opposite"):
                    order = a.row, a.pos, b.row, b.pos
                    if label not in examples or order < examples[label][0]:
                        examples[label] = order, a, b
    return dict(positions=len(involved), all=dict(all_pairs, total=all_pairs.total()),
                after_first=dict(later, total=later.total()),
                examples={k: example(a, b, rows, cues, reader) for k, (_, a, b) in examples.items()})


def main(base, dest):
    if dest.exists():
        raise FileExistsError(dest)
    tape = base/"wikitext2-consequences/tape"
    dataset = base/"wikitext2/dataset"
    docs, gen = base/"wikitext2-document", base/"wikitext2-probability"
    out = gen/"confirmed"
    receipt = load(GEN/"results.json")
    assert check(gen, out)["inputs"] == receipt["inputs"] == inputs(tape, docs, base/"wikitext2-rails", gen)
    assert digest(out/"recordings.json") == receipt["recordings"]
    assert digest(GEN/"replay.py") == receipt["audit"]["reader"]
    assert all((dataset/f"{s}-00000-of-00001.parquet").is_file() for s in ("train", "validation"))
    words = load(tape/"vocab.json")
    successors, cues, inventory = training(tape, gen, docs, scoring.records(dataset, "train"), words)
    assert inventory["events"] == receipt["audit"]["training"]["single"]["events"]
    assert inventory["edges"] == receipt["unseen_pair_new_trace"]["base_pairs"]
    reader = Reader(tape, gen/"one")
    rows = scoring.records(dataset, "validation")
    cases, sites, later = references(rows, out, reader, successors, receipt)
    result = dict(audit=digest(Path(__file__)), parent=digest(GEN/"results.json"),
                  recordings=receipt["recordings"], training=inventory, later_reference=later,
                  prompt=spread(sites, words, successors, cues, reader.words.frequency),
                  pairs=compare(sites, rows, cues, reader))
    result["free"] = {arm: {seed: sampled(cases, out, reader, successors, arm, seed,
                                         receipt["free"][str(seed)][arm]) for seed in SEEDS}
                      for arm in ("single", "single-handoff")}
    save(dest, result)
    print(dest, digest(dest))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*map(Path, sys.argv[1:]))
