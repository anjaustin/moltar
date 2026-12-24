"""Collect the sealed document receipts into one verified record.

    python -IB collect.py TAPE RUN EVAL REPLAY TOPIC GAP NEW_RESULTS
"""
from pathlib import Path
import importlib.util
import sys

HERE = Path(__file__).resolve().parent
META = HERE.parent
sys.path[:0] = [str(META.parent/"plasticity"), str(HERE), str(META)]
from stream import digest, load, save

_spec = importlib.util.spec_from_file_location("document_build", HERE/"build.py")
sealed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sealed)


def main(tape, run, evals, replay, topic, gap, out):
    check = sealed.verify_seal(tape, run)
    sealed_sha = digest(run/"sealed.json")
    validation = load(evals/"validation.json")
    assert validation["sealed"] == sealed_sha and validation["reader"] == digest(HERE/"evaluate.py")
    for name, sha in validation["recordings"].items():
        assert digest(evals/name) == sha
    replayed = load(replay)
    assert replayed["sealed"] == sealed_sha and replayed["reader"] == digest(HERE/"replay.py")
    topics = load(topic)
    assert topics["reader"] == digest(HERE/"topic.py") and topics["validation"] == digest(evals/"validation.json")
    gaps = load(gap)
    assert gaps["sealed"] == sealed_sha and gaps["validation"] == digest(evals/"validation.json")
    assert gaps["reader"] == digest(HERE/"gap.py")
    arms = {}
    for name, arm in check["arms"].items():
        s = arm["stats"]
        arms[name] = dict(mask=arm["mask"], rows=s["rows"], events_first=s["events_first"], hits_first=s["hits_first"],
                          events_second=s["events_second"], hits_second=s["hits_second"],
                          stream_ns=s["stream_ns"], peak_rss=s["peak_rss"],
                          state_bytes=(run/name/"state.bin").stat().st_size,
                          document_bytes=(run/name/"document.bin").stat().st_size, **s["fabric"])
    scores = {n: dict(v["text"]) for n, v in validation["forced"]["scores"].items()}
    free = {n: dict(status=v["status"], **v["counts"], distinct_cycles=v["distinct_cycles"],
                    top_cycles=v["top_cycles"]) for n, v in validation["free"].items()}
    result = dict(
        scope="One pass from blank on the pinned WikiText-2 training tape. Validation is the previously "
              "examined split scored once per sealed arm. The official test split stays reserved. "
              "The 16 kept units, class, order and margin of 2 were fixed before training.",
        sealed=sealed_sha, validation=digest(evals/"validation.json"), replay=digest(replay),
        topic=digest(topic), gap=digest(gap),
        sources=check["inputs"]["sources"], circuits=check["circuits"], verification=check["verification"],
        half_equals_full_at_half=check["half_equals_full_at_half"],
        earlier_arms_unchanged=check["earlier_arms_unchanged"],
        compiler=check["compiler"].splitlines()[0], arms=arms,
        training_paired=check["paired"], validation_nonblank=scores,
        validation_paired={k: dict(v) for k, v in validation["forced"]["paired"].items()},
        validation_target_groups={k: {g: dict(c) for g, c in v.items()}
                                  for k, v in validation["forced"]["target_groups"].items()},
        validation_source={n: dict(t) for n, t in validation["forced"]["source"].items()},
        validation_selected={n: dict(t) for n, t in validation["forced"]["selected"].items()},
        free_generation=free, frequency_reader=validation["frequency"],
        earlier_recordings_matched=validation["earlier_recordings_matched"],
        topic_measure=topics["measurements"], topic_comparisons=topics["comparisons"],
        generative_gap=gaps["measurements"], replayed=replayed["stats"])
    save(out, result)
    print({n: s["correct"] for n, s in scores.items()})
    print("Saved", digest(out))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 8:
        sys.exit("python -IB collect.py TAPE RUN EVAL REPLAY TOPIC GAP NEW_RESULTS")
    main(*map(Path, sys.argv[1:]))
