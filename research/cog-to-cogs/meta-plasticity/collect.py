"""Collect the sealed training, validation and replay receipts into one record.

    python -IB collect.py TAPE RUN EVAL REPLAY NEW_RESULTS
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"plasticity"), str(HERE)]
from stream import digest, load, save
import build as sealed

CONTEXT = {  # Earlier readers on the same nonblank validation units, for context only.
    "frequency": 34290, "nine-switch always writable": 39031, "nine-switch controlled": 39531,
    "delayed responses": 37692, "learned attention": 42043, "row-end writes": 42777}


def main(tape, run, evals, replay, out):
    seal = sealed.verify_seal(tape, run)
    validation = load(evals/"validation.json")
    assert validation["sealed"] == digest(run/"sealed.json")
    assert validation["reader"] == digest(HERE/"evaluate.py")
    for name, sha in validation["recordings"].items():
        assert digest(evals/name) == sha
    checked = load(replay)
    assert checked["sealed"] == digest(run/"sealed.json") and checked["reader"] == digest(HERE/"replay.py")
    arms = {}
    for name, arm in seal["arms"].items():
        s = arm["stats"]
        arms[name] = dict(mask=arm["mask"], rows=s["rows"], events_first=s["events_first"], hits_first=s["hits_first"],
                          events_second=s["events_second"], hits_second=s["hits_second"],
                          stream_ns=s["stream_ns"], peak_rss=s["peak_rss"],
                          state_bytes=(run/name/"state.bin").stat().st_size,
                          class_scores_bytes=(run/name/"pooled.bin").stat().st_size, **s["fabric"])
    scores = {n: dict(v["text"]) for n, v in validation["forced"]["scores"].items()}
    free = {n: dict(status=v["status"], **v["counts"], distinct_cycles=v["distinct_cycles"])
            for n, v in validation["free"].items()}
    result = dict(
        scope="One pass from blank on the pinned WikiText-2 training tape. Validation is the previously "
              "examined split scored once per sealed arm. The official test split stays reserved.",
        sealed=digest(run/"sealed.json"), validation=digest(evals/"validation.json"), replay_receipt=digest(replay),
        sources=seal["inputs"]["sources"], circuits=seal["circuits"], verification=seal["verification"],
        half_equals_full_at_half=seal["half_equals_full_at_half"], compiler=seal["compiler"].splitlines()[0],
        arms=arms, training_paired=seal["paired"], validation_nonblank=scores,
        validation_paired={k: dict(v) for k, v in validation["forced"]["paired"].items()},
        validation_source={n: {k: v for k, v in sorted(t.items(), key=lambda kv: int(kv[0]))}
                           for n, t in validation["forced"]["source"].items()},
        validation_selected={n: {k: v for k, v in sorted(t.items(), key=lambda kv: int(kv[0]))}
                             for n, t in validation["forced"]["selected"].items()},
        free_generation=free, frequency_reader=validation["frequency"], earlier_readers_for_context=CONTEXT,
        replayed=checked["arms"])
    save(out, result)
    print({n: s["correct"] for n, s in scores.items()})


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 6:
        sys.exit("python -IB collect.py TAPE RUN EVAL REPLAY NEW_RESULTS")
    main(*map(Path, sys.argv[1:]))
