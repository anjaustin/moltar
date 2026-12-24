"""Measure the gap between predicting on true text and generating freely.

For every prompt, compare the decision made with the true text as history,
the free response, and how much history each generated decision read. Free
decisions are recovered by presenting each prompt plus its generated units
as an ordinary read and requiring the same answers.

    python -IB gap.py RUN_DIR EVAL_DIR NEW_RECEIPT
"""
from collections import Counter
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
META = HERE.parent
sys.path.insert(0, str(META.parent/"plasticity"))
from stream import digest, load, save

COMMIT = struct.Struct("<4I")  # answer, depth, source, selected
ABSENT = 2**32-1
ARMS = ("document", "document-class", "document-prefix", "learned", "pooled-only")
POSITIONS = 5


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


def decide(run, arm, sequences):
    """The frozen fabric's decision at every unit of every sequence."""
    with TemporaryDirectory() as tmp:
        tape, out = Path(tmp)/"tape.bin", Path(tmp)/"out.bin"
        with tape.open("wb") as f:
            for row in sequences:
                f.write(struct.pack(f"<{len(row)+1}I", *row, 0))
        subprocess.run([run/"fabric", "forced", tape, run/arm, out], check=True)
        stream = COMMIT.iter_unpack(out.read_bytes())
        result = [[next(stream) for _ in range(len(row)+1)] for row in sequences]
    assert next(stream, None) is None
    return result


def block(f, words):
    n, = struct.unpack("<Q", f.read(8))
    data = memoryview(f.read(4*n*words)).cast("I")
    assert len(data) == n*words
    return data, n


def training_bigrams(state):
    """Observed pairs of successive units: the outcomes counted at root addresses."""
    with state.open("rb") as f:
        f.read(4)  # longest allocated history
        cells, n = block(f, 8)
        for words in (1, 4, 1, 4):  # visits, missed records, recent, address scores
            block(f, words)
        edges, m = block(f, 4)
    root = {k: cells[8*k+1] for k in range(1, n) if not cells[8*k]}
    return {(root[edges[4*k]], edges[4*k+1]) for k in range(1, m) if edges[4*k] in root}


def main(run, evals, out):
    prompts = list(rows(evals/"free.bin"))
    text = list(rows(evals/"forced.bin"))
    starts = []
    for prompt in prompts:
        index = starts[-1]+1 if starts else 0
        while text[index][:len(prompt)] != prompt:
            index += 1
        starts.append(index)
    seen = training_bigrams(run/"learned/state.bin")
    natural = Counter()
    for row in text:
        for a, b in zip(row, row[1:]):
            if a != ABSENT and b != ABSENT:
                natural["pairs"] += 1
                natural["unseen in training"] += (a, b) not in seen
    result = dict(training_bigrams=len(seen), true_validation_pairs=dict(natural))
    for arm in ARMS:
        generated = list(responses(evals/f"{arm}-free.bin"))
        assert len(generated) == len(prompts)
        on_true = decide(run, arm, text)
        on_own = decide(run, arm, [prompt+emitted for (_, emitted), prompt in zip(generated, prompts)])
        given, true_at, true_depth, depth, own_at, novel, later, survival = (Counter() for _ in range(8))
        for (_, emitted), prompt, index, own in zip(generated, prompts, starts, on_own):
            n = len(prompt)
            true = text[index][n:]
            assert [d[0] for d in own[n:n+len(emitted)]] == emitted  # Same history, same decision.
            for j in range(min(POSITIONS, len(true))):
                true_at[j+1] += 1
                given[j+1] += on_true[index][n+j][0] == true[j]
                true_depth[j+1] += on_true[index][n+j][1]
                survival[j+1] += emitted[:j+1] == true[:j+1]
            broken = False
            for j, unit in enumerate(emitted):
                depth[j+1] += own[n+j][1]
                own_at[j+1] += 1
                previous = emitted[j-1] if j else prompt[-1]
                if previous != ABSENT and unit != ABSENT:
                    novel["pairs"] += 1
                    novel["unseen in training"] += (previous, unit) not in seen
                if j >= len(true):
                    continue
                if broken:
                    later["units after the first mismatch"] += 1
                    later["equal to the true unit"] += unit == true[j]
                elif unit != true[j]:
                    broken = True
        result[arm] = dict(
            generated_units=sum(own_at.values()),
            given_true_text={f"unit {j}": [given[j], true_at[j]] for j in sorted(true_at)},
            free_response_still_on_true_text={f"through unit {j}": [survival[j], true_at[j]] for j in sorted(true_at)},
            history_units_read={f"unit {j}": [round(depth[j]/own_at[j], 2), round(true_depth[j]/true_at[j], 2)]
                                for j in range(1, POSITIONS+1) if j in own_at and j in true_at},
            generated_pairs=dict(novel), after_the_first_mismatch=dict(later))
    save(out, dict(measurements=result, reader=digest(Path(__file__)), sealed=digest(run/"sealed.json"),
                   validation=digest(evals/"validation.json")))
    for arm in ARMS:
        m = result[arm]
        pick = lambda table, key, js: [m[table][key(j)] for j in js]
        unit = f"unit {{}}".format
        print(arm, "generated units", m["generated_units"])
        print("  right given true text [right, positions] at units 1..5:",
              pick("given_true_text", unit, (1, 2, 3, 4, 5)))
        print("  free response still exactly on true text [responses, positions]:",
              pick("free_response_still_on_true_text", lambda j: f"through unit {j}", (1, 2, 3, 4, 5)))
        print("  history units read [own output, true text] at units 1..5:",
              pick("history_units_read", unit, (1, 2, 3, 4, 5)))
        print("  generated pairs", m["generated_pairs"], "| after first mismatch", m["after_the_first_mismatch"])
    print("training bigrams", result["training_bigrams"], "| true validation pairs", result["true_validation_pairs"])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB gap.py RUN_DIR EVAL_DIR NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
