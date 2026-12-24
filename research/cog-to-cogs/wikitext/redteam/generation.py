"""Reconstruct free decoding from raw cue masks, without importing the model."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import digest, line, lock, save, start
from reader import corpus
from decisions import Tables, combine, route


class Latches:
    """One byte per (current address, possible vote), in a single integer.

    Each input selects one column of the original associations. The write
    mask covers ALL slots for each responding row. The new value has just
    its winning slot occupied. Compare entire registers, including rows
    never read during this response, without relying on a digest.
    """
    def __init__(self, tables):
        self.width = (len(tables.words)+7)//8
        self.enable, self.select = bytearray(), bytearray()
        self.spans = {}
        self.bits = [bytes((v >> j) & 1 for v in range(256)) for j in range(8)]
        for k, (active, d, t) in tables.votes.items():
            pos = len(self.select)//self.width
            all_votes = combine(d, t)
            self.spans[k] = (8*pos, (1 << (8*len(all_votes)))-1, list(all_votes))
            on = active.to_bytes(self.width, "little")
            for mask in all_votes.values():
                self.enable.extend(on)
                self.select.extend(mask.to_bytes(self.width, "little"))

    @lru_cache(maxsize=4096)
    def column(self, x):
        if x < 0:
            return 0, 0
        byte, bit = divmod(x, 8)
        def across(matrix):
            return int.from_bytes(matrix[byte::self.width].translate(self.bits[bit]), "little")
        return across(self.enable), across(self.select)

    def endpoints(self, k, first, last, default):
        if k not in self.spans:
            return default, default
        shift, mask, targets = self.spans[k]
        def read(value):
            hit = (value >> shift) & mask
            if not hit:
                return default
            assert hit.bit_count() == 1 and hit.bit_length() % 8 == 1
            return targets[(hit.bit_length()-1)//8]
        return read(first), read(last)


def run(tables, memory, prompt):
    """Return all emissions, stop reason, repeated-state index and decision trace."""
    history, emitted, trace = [], [], []
    visited = {}
    active = occupied = first = last = 0
    def feed(x):
        nonlocal active, occupied, first, last
        history.append(x)
        if memory is not None and x > 0:
            active |= 1 << x
            write, votes = memory.column(x)
            first |= votes & ~occupied
            last = (last & ~write) | votes
            occupied |= write
    for x in prompt:
        feed(x)
    while True:
        k = history[-1]
        state = k, first, last
        if state in visited:
            return emitted, "cycle", visited[state], trace
        visited[state] = len(emitted)
        if k < 0:
            return emitted, "missing", None, trace
        freq = tables.best[k]
        a = b = freq
        source = "frequency"
        if memory is not None:
            a, b = memory.endpoints(k, first, last, freq)
            direct, transfer = tables.signals(history, active)
            # Compare both registers read at every step with a fresh ordered
            # scan of the original masks, including repeated inputs.
            assert (a, b) == route(history, combine(direct, transfer), freq)
            if direct or transfer:
                source = "both" if direct and transfer else "direct" if direct else "transfer"
        y = a if a == b else -2
        trace.append((k, freq, a, b, y, source))
        if y <= 0:
            return emitted, "end" if not y else "conflict", None, trace
        assert y in tables.edges[k]
        emitted.append(y)
        feed(y)


def possible(tables):
    result = {k:{y} for k, y in tables.best.items()}
    for k, (_, d, t) in tables.votes.items():
        result[k].update(d, t)
    return result


def ending(graph):
    """Reverse reachability from END, relaxing all history constraints."""
    parents = defaultdict(set)
    for k, ys in graph.items():
        for y in ys:
            parents[y].add(k)
    seen, todo = {0}, [0]
    while todo:
        for k in parents[todo.pop()] - seen:
            seen.add(k)
            todo.append(k)
    return seen - {0}


def sequence(words, ids):
    return b" ".join(words[x] for x in ids).decode()


def rotation(cycle):
    return min(tuple(cycle[i:]+cycle[:i]) for i in range(len(cycle)))


def summary(tables, possible_outputs, outputs, result, record, prefix, expected, training, eligible):
    emitted, status, start, trace = result
    generated = (" "+sequence(tables.words, emitted)) if emitted else ""
    full = prefix+generated.encode()
    matched = 0
    for x, target in zip(emitted, expected):
        if x != target:
            break
        matched += 1
    c = outputs["counts"]
    c["prompts"] += 1
    c["emitted"] += len(emitted)
    c["nonempty"] += bool(emitted)
    c["correct_first"] += matched > 0
    c["exact"] += full == record and status == "end"
    c["exact_bytes"] += full == record
    c["full_train_row_after_emission"] += bool(emitted) and full in training
    c["exact_new_record"] += full == record and status == "end" and record not in training
    c["end_with_output"] += status == "end" and bool(emitted)
    c["end_new_record"] += status == "end" and record not in training
    c["end_without_text"] += status == "end" and not generated.strip()
    c["emitted_all_frequency"] += bool(emitted) and all(x[1] == x[4] for x in trace[:len(emitted)])
    c["ever_differed_from_frequency"] += any(x[1] != x[4] for x in trace)
    c["changed_emitted_units"] += sum(x[1] != x[4] for x in trace[:len(emitted)])
    outputs["status"][status] += 1
    outputs["length"][len(emitted)] += 1
    outputs["initial_correct_units"][matched] += 1
    outputs["emissions"][tuple(emitted)] += bool(emitted)
    outputs["statuses_by_new" if record not in training else "statuses_by_duplicate"][status] += 1
    outputs["read_source"].update(x[-1] for x in trace)
    if status == "cycle":
        loop = emitted[start:]
        assert loop
        cycle = rotation(loop)
        outputs["cycles"][cycle] += 1
        outputs["periods"][len(loop)] += 1
        outputs["cycle_entry"][start] += 1
        c["cycle_freq_path"] += all(x[1] == x[4] for x in trace[start:])
        c["cycle_no_trigger"] += all(x[-1] == "frequency" for x in trace[start:])
        c["cycle_forced_all_histories"] += all(len(possible_outputs[k]) == 1 for k in loop)
    if status == "end":
        outputs["ended_from"][sequence(tables.words, [trace[-1][0]])] += 1
        outputs["ends"][generated] += 1
    if eligible:
        outputs["reference_available"][status] += 1
    return dict(generated=generated, emitted_units=len(emitted), status=status)


def matches(tables, responses, texts):
    """Find each longest contiguous match strictly inside an individual training row.

    Build a trie of the generated substrings. Streaming one training row at a
    time marks each matching node with its first witness (1-based row, 0-based unit).
    """
    trie = {}
    for _, emitted in responses:
        for start in range(len(emitted)):
            node = trie
            for i in range(start, len(emitted)):
                node = node.setdefault(emitted[i], {})
    for row, raw in enumerate(texts, 1):
        active = []
        for j, w in enumerate(raw.split(b" ") if raw else ()):
            x = tables.id[w]
            active.append((trie, j))
            active = [(node[x], start) for node, start in active if x in node]
            for node, start in active:
                node.setdefault(None, (row, start))
    results = {}
    lengths, counts = Counter(), Counter()
    for row, emitted in responses:
        length, where = 0, None
        for start in range(len(emitted)):
            node = trie
            for i in range(start, len(emitted)):
                node = node[emitted[i]]
                if None not in node:
                    break
                if i+1-start > length:
                    length = i+1-start
                    where = (start, *node[None])
        if emitted:
            assert where
            j, train_row, k = where
            assert [tables.words[x] for x in emitted[j:j+length]] == texts[train_row-1].split(b" ")[k:k+length]
            lengths[length] += 1
            counts["nonempty"] += 1
            counts["entire_emission"] += length == len(emitted)
            counts["entire_emission_8_or_more"] += length == len(emitted) and length >= 8
            counts["length_8_or_more"] += len(emitted) >= 8
            counts["match_8_or_more"] += length >= 8
        results[row] = (length, where)
    return results, dict(counts=counts, longest_match_histogram=lengths)


def finish(tables, stats):
    common = stats.pop("emissions")
    stats["counts"]["distinct_nonempty"] = sum(n > 0 for n in common.values())
    stats["common_emissions"] = [(sequence(tables.words, ids), n) for ids, n in common.most_common(10) if n]
    cycles = []
    for ids, n in stats.pop("cycles", Counter()).most_common():
        details = []
        for k in ids:
            _, d, t = tables.votes.get(k, (0, {}, {}))
            best = tables.best[k]
            details.append(dict(unit=tables.words[k].decode(), best=tables.words[best].decode() if best else "<END>",
                                direct_cues=sum(v.bit_count() for v in d.values()),
                                transfer_cues=sum(v.bit_count() for v in t.values()),
                                other_targets=len((d.keys() | t.keys())-{tables.best[k]})))
        cycles.append(dict(count=n, units=sequence(tables.words, ids), addresses=details))
    stats["cycles"] = cycles
    return stats


def check(tables, out):
    texts = corpus("train")
    training = set(texts)
    memory = Latches(tables)
    allowed = possible(tables)
    paths = {"observed":ending(tables.edges), "votable":ending(allowed),
             "frequency":ending({k:{y} for k, y in tables.best.items()})}
    sources = Counter()
    stats = {k:defaultdict(Counter) for k in ("order", "frequency")}
    cross, repeated = Counter(), Counter()
    samples, details = [], []
    with (out/"free.jsonl").open("xb") as capture:
        for row, text in enumerate(corpus("validation"), 1):
            words = list(re.finditer(rb"\S+", text))
            if len(words) <= 8:
                continue
            prefix = text[:words[7].end()]
            assert text[len(prefix):].startswith(b" ")
            prompt = [tables.id.get(w, -1) for w in prefix.split(b" ")]
            expected = [tables.id.get(w, -1) for w in text[len(prefix)+1:].split(b" ")]+[0]
            repeated[prefix] += 1
            start = prompt[-1]
            sources.update(prompts=1, duplicate_rows=int(text in training), missing=int(start < 0))
            for name, keys in paths.items():
                sources["can_reach_end_"+name] += start in keys
            edges = list(zip([start]+expected[:-1], expected))
            possible_reference = all(y in tables.edges.get(k, {}) for k, y in edges)
            votable = all(y in allowed.get(k, set()) for k, y in edges)
            sources["all_reference_edges"] += possible_reference
            sources["all_reference_edges_and_new"] += possible_reference and text not in training
            sources["all_reference_votable"] += votable
            sources["all_reference_votable_and_new"] += votable and text not in training
            row_data = dict(row=row, duplicate=text in training, all_edges=possible_reference, all_votable=votable)
            for mode, mem in (("order", memory), ("frequency", None)):
                result = run(tables, mem, prompt)
                emitted, status, entry, trace = result
                item = summary(tables, allowed, stats[mode], result, text, prefix, expected, training, possible_reference)
                if mode == "order":
                    capture.write(line(dict(row=row, prompt=prefix.decode(), **item)))
                    samples.append((row, emitted))
                row_data[mode] = dict(status=status, emitted=emitted, entry=entry, trace=trace)
            a, b = row_data["order"], row_data["frequency"]
            cross[a["status"]+"_"+b["status"]] += 1
            if a["status"] == b["status"] == "cycle":
                x, y = (rotation(z["emitted"][z["entry"]:]) for z in (a, b))
                cross["same_cycle_up_to_rotation"] += x == y
            details.append(row_data)
    evidence, overlap = matches(tables, samples, texts)
    with (out/"routes.jsonl").open("xb") as f:
        for item in details:
            f.write(line(dict(**item, training_match=evidence[item["row"]])))
    return dict(examples=sources, distinct_prompts=len(repeated), possible_end_from_vocab={k:len(v) for k,v in paths.items()},
                comparing_outcomes=cross, overlap=overlap, modes={k:finish(tables, v) for k,v in stats.items()},
                recordings={n:digest(out/n) for n in ("free.jsonl", "routes.jsonl")})


if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = ("reader.py", "decisions.py", "generation.py")
    frozen = start(out, names)
    begin = perf_counter_ns()
    report = check(Tables(), out)
    assert frozen == lock(names)
    save(out/"summary.json", report)
    save(out/"elapsed.json", dict(elapsed_ns=perf_counter_ns()-begin))
    print(report["examples"], report["modes"]["order"]["status"], report["recordings"])
