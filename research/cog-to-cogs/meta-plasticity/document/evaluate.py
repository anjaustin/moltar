"""Score the sealed document arms with the original WikiText-2 protocol.

The earlier learned, pooled-only and blank arms are rerun on the same
validation recording. Their outputs must match the earlier recordings
byte for byte. The zero-score blank arm must repeat the earlier frequency
reader. Validation is scored once per arm.

    python -IB evaluate.py DATASET_DIR TAPE_DIR RUN_DIR EARLIER_META_EVAL_DIR EARLIER_PLASTIC_EVAL_DIR NEW_EVAL_DIR
"""
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
META = HERE.parent
PLASTIC = META.parent/"plasticity"
sys.path[:0] = [str(PLASTIC), str(META), str(HERE)]
from stream import digest, load, save

# The original preparation, scoring, paired comparison and response parser.
_spec = importlib.util.spec_from_file_location("plastic_evaluate", PLASTIC/"evaluate.py")
scoring = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scoring)
_spec = importlib.util.spec_from_file_location("document_build", HERE/"build.py")
building = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(building)

ARMS = ("document", "document-class", "document-prefix", "learned", "pooled-only", "blank")
PAIRS = (("document", "learned"), ("document-class", "pooled-only"))
EARLIER = ("learned", "pooled-only", "blank")
COMMIT = struct.Struct("<4I")  # answer, depth, source, selected
ABSENT = 2**32-1


def infer(run, out, name, mode):
    path = out/f"{name}-{mode}.bin"
    assert not path.exists()
    start = perf_counter_ns()
    subprocess.run([run/"fabric", mode, out/f"{mode}.bin", run/name, path], check=True)
    return perf_counter_ns()-start


def forced_scores(out, rows, prompts, vocab, separator):
    tapes = {n: COMMIT.iter_unpack((out/f"{n}-forced.bin").read_bytes()) for n in ARMS}
    scores = defaultdict(lambda: defaultdict(Counter))
    paired = defaultdict(Counter)
    groups = {f"{a} versus {b}": {label: Counter() for label in
                                  ("earlier in the document", "not earlier in the document")}
              for a, b in PAIRS}
    sources, selected = {n: Counter() for n in ARMS}, {n: Counter() for n in ARMS}
    first = {n: {} for n in ARMS}
    for i, text in enumerate(rows, 1):
        parts = text.split(separator) if text else []
        seen = set()
        for pos, w in enumerate((*parts, None)):
            y = vocab.get(w, -1)
            kind = "end" if w is None else "text" if w.strip() else "whitespace_or_empty"
            earlier = y >= 0 and y in seen
            guesses = {}
            for n, tape in tapes.items():
                answer, depth, source, choice = next(tape)
                guesses[n] = -1 if answer == ABSENT else answer
                sources[n][source] += 1
                selected[n][choice] += 1
                if prompts.get(i, (None, None))[1] == pos:
                    first[n][i] = guesses[n]
            for n, p in guesses.items():
                for label in ("all", kind):
                    scoring.score(scores[n][label], p, y)
            if kind == "text":
                for a, b in PAIRS:
                    scoring.compare(paired[f"{a} versus {b}"], guesses[a], guesses[b], y)
                    where = "earlier in the document" if earlier else "not earlier in the document"
                    scoring.compare(groups[f"{a} versus {b}"][where], guesses[a], guesses[b], y)
            if y >= 0:
                seen.add(y)
    assert all(next(t, None) is None for t in tapes.values())
    assert all(len(first[n]) == len(prompts) for n in ARMS)
    for n in ARMS:
        assert sources[n].total() == selected[n].total() == scores[n]["all"]["total"]
        for s in scores[n].values():
            assert s["total"] == sum(s[k] for k in ("correct", "missing", "conflict", "wrong"))
    for name, c in paired.items():
        a, b = name.split(" versus ")
        assert c["net"] == scores[a]["text"]["correct"]-scores[b]["text"]["correct"]
        assert sum(groups[name][k]["net"] for k in groups[name]) == c["net"]
        assert sum(groups[name][k]["total"] for k in groups[name]) == c["total"]
    return dict(scores=scores, paired=paired, target_groups=groups,
                source=sources, selected=selected), first


def free_scores(out, rows, prompts, words, separator, first):
    result = {}
    for n in ARMS:
        totals, status, cycles = Counter(), Counter(), Counter()
        with (out/f"{n}-free.bin").open("rb") as f:
            for i, (prefix, _) in prompts.items():
                state, entry, emitted = scoring.free_response(f)
                assert first[n][i] == (emitted[0] if emitted else 0 if state == "end" else -1)
                text = rows[i-1]
                target = text[len(prefix):]
                suffix = b"".join(separator+words[x] for x in emitted)
                body = not prefix.lstrip().startswith(b"=")
                totals["emitted"] += len(emitted)
                totals["longest"] = max(totals["longest"], len(emitted))
                totals["correct_first"] += bool(emitted) and target.split(separator)[1] == words[emitted[0]]
                exact = state == "end" and suffix == target
                totals["exact"] += exact
                totals["exact_body"] += exact and body
                totals["end_with_letters"] += state == "end" and any(c.isalpha() for c in suffix.decode())
                status[state] += 1
                if state == "cycle":
                    loop = emitted[entry:]
                    cycles[min(loop[j:]+loop[:j] for j in range(len(loop)))] += 1
            assert not f.read(1)
        result[n] = dict(counts=totals, status=status, distinct_cycles=len(cycles),
                         top_cycles=[(separator.join(words[x] for x in loop).decode(), c)
                                     for loop, c in cycles.most_common(3)])
    return result


def frequency_check(out, earlier):
    """With every score at zero the fabric is the earlier frequency reader, decision for decision."""
    mine = struct.iter_unpack("<4I", (out/"blank-forced.bin").read_bytes())
    theirs = struct.iter_unpack("<6I", (earlier/"feedback-forced.bin").read_bytes())
    total = identical = 0
    for (answer, *_), (base, *_) in zip(mine, theirs, strict=True):
        total += 1
        identical += answer == base
    return dict(recording=digest(earlier/"feedback-forced.bin"), units=total, identical=identical)


def earlier_check(out, earlier):
    prior = load(earlier/"validation.json")
    result = {}
    for n in EARLIER:
        recordings = {}
        for mode in ("forced", "free"):
            name = f"{n}-{mode}.bin"
            recordings[name] = digest(out/name) == digest(earlier/name)
        assert all(recordings.values()), (n, recordings)
        result[n] = recordings
    return result, prior


def evaluate(directory, tape, run, earlier, plasticity, out):
    seal = building.verify_seal(tape, run)
    out.mkdir(parents=True, exist_ok=False)
    separator = bytes.fromhex(seal["inputs"]["tape"]["separator"])
    rows, prompts, words, vocab = scoring.prepare(directory, tape, out, separator)
    elapsed = {}
    for n in ARMS:
        for mode in ("forced", "free"):
            elapsed[f"{n}-{mode}"] = infer(run, out, n, mode)
    forced, first = forced_scores(out, rows, prompts, vocab, separator)
    free = free_scores(out, rows, prompts, words, separator, first)
    frequency = frequency_check(out, plasticity)
    matched, prior = earlier_check(out, earlier)
    assert frequency["units"] == frequency["identical"], frequency
    for n in EARLIER:
        assert all(dict(forced["scores"][n][k]) == prior["forced"]["scores"][n][k]
                   for k in forced["scores"][n])
        for key in ("counts", "status"):
            assert dict(free[n][key]) == prior["free"][n][key]
    assert building.verify_seal(tape, run) == seal
    result = dict(sealed=digest(run/"sealed.json"), reader=digest(Path(__file__)), rows=len(rows),
                  prompts=len(prompts), elapsed_ns=elapsed, forced=forced, free=free,
                  frequency=frequency, earlier_recordings_matched=matched,
                  recordings={p.name: digest(p) for p in sorted(out.iterdir())})
    save(out/"validation.json", result)
    for n in ARMS:
        print(n, "nonblank", dict(forced["scores"][n]["text"]), "free", free[n]["status"],
              "exact body", free[n]["counts"]["exact_body"], flush=True)
    print("Paired", {k: dict(v) for k, v in forced["paired"].items()}, flush=True)
    print("Target groups", {k: {g: dict(c) for g, c in v.items()} for k, v in forced["target_groups"].items()}, flush=True)
    print("Sources", {n: dict(t) for n, t in forced["source"].items()}, flush=True)
    print("Frequency reader", frequency, "earlier matched", matched, flush=True)
    print("Saved", digest(out/"validation.json"))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 7:
        sys.exit("python -IB evaluate.py DATASET_DIR TAPE_DIR RUN_DIR EARLIER_META_EVAL_DIR "
                 "EARLIER_PLASTIC_EVAL_DIR NEW_EVAL_DIR")
    evaluate(*map(Path, sys.argv[1:]))
