"""Readers shared by the audit of the native recordings and the Python replay."""
import importlib.util
from pathlib import Path
import struct
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measure import DOC, MODES, PAIRS, digest, inputs, load, match, save, scoring


def module(name):
    spec = importlib.util.spec_from_file_location("document_"+name, DOC/f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


topic = module("topic")
ABSENT = topic.ABSENT


class Response(NamedTuple):
    status: str
    entry: int
    units: tuple

    def first(self):
        if self.units:
            return self.units[0]
        return 0 if self.status == "end" else ABSENT

    def loop(self):
        assert self.status == "cycle"
        period = self.units[self.entry:]
        return min(period[j:]+period[:j] for j in range(len(period)))


class Step(NamedTuple):
    local: int
    answer: int
    wins: tuple


def verify(tape, base, out):
    receipt = load(out/"recordings.json")
    assert receipt["inputs"] == inputs(tape, base)
    assert receipt["build"]["binary"] == digest(out/"rails")
    assert receipt["build"]["header"] == digest(out/"document.h")
    for p, sha in receipt["files"].items():
        assert digest(out/p) == sha, p
    for arm, control in PAIRS.items():
        assert match(base/"eval", out/arm, arm, control) == receipt["matched"][arm]
    return receipt


def recordings(folder, count):
    responses = {}
    for mode in MODES:
        with (folder/f"{mode}.bin").open("rb") as f:
            responses[mode] = [Response(*scoring.free_response(f)) for _ in range(count)]
            assert not f.read(1)
    branches = {}
    with (folder/"branches.bin").open("rb") as f:
        while header := f.read(16):
            key = struct.unpack("<IQI", header)  # prompt index, decision index, reconnect
            assert key not in branches and key[0] < count and key[2] in (0, 1)
            branches[key] = Response(*scoring.free_response(f))
    return responses, branches


def traces(folder, mixed):
    with (folder/"trace.bin").open("rb") as f:
        for response in mixed:
            n, = struct.unpack("<Q", f.read(8))
            assert n == len(response.units)+(response.status != "cycle")
            steps = []
            for _ in range(n):
                local, answer, count = struct.unpack("<IIQ", f.read(16))
                wins = tuple(struct.iter_unpack("<10I", f.read(40*count)))
                assert len(wins) == count
                steps.append(Step(local, answer, wins))
            yield steps
        assert not f.read(1)


def boundaries(base, folder):
    """Align to the recorded external clock, including each pre-input forecast."""
    ev = base/"eval"
    prompts = list(topic.rows(ev/"free.bin"))
    decisions = struct.iter_unpack("<II", (folder/"observed.bin").read_bytes())
    result = []
    for row_id, row in enumerate(topic.rows(ev/"forced.bin"), 1):
        values = [next(decisions) for _ in range(len(row)+1)]
        if len(result) == len(prompts):
            continue
        q = prompts[len(result)]
        if row[:len(q)] != q:
            continue
        history = [(0, ABSENT-1)] + [(x, values[j][1]) for j, x in enumerate(q)]
        result.append((row_id, history, values[len(q)], tuple(row[len(q):])))
    assert next(decisions, None) is None and len(result) == len(prompts)
    return result
