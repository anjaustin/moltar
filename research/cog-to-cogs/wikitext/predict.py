"""Reload the trained state, generate through learned END, or score validation."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import FILES, records
from load import TrainedSpeaker, order_sources
from train_order import TrainingOrder
from ordered import Order, cell


def restore(directory):
    model = TrainedSpeaker(directory)
    info = json.loads((directory/"order-trained.json").read_bytes())
    raw = (directory/"order.json").read_bytes()
    if (sha256(raw).hexdigest() != info["order_sha256"] or
            info["inputs"]["model_sha256"] != model.receipt["model_sha256"] or
            info["inputs"]["sources"] != order_sources() or not info["inputs"]["local"]):
        raise ValueError("Order checkpoint mismatch")
    agent = TrainingOrder(model)
    agent.policy = {int(k):tuple(v) for k, v in json.loads(raw).items()}
    assert set(agent.policy) == set(agent.keys)
    return agent, info


class GeneratingOrder(Order):
    """Eager Order.generate with the one-hot latches stored by occupied address."""
    def __init__(self, trained):
        self.model = trained.model
        self.high = trained.high
        self.policy = trained.policy
        self.local = True
        self.by_key = trained.by_key
        self.columns = {}

    def advance(self, x):
        self.current = x
        if x not in self.columns:
            self.columns[x] = [(k, y) for k, bank in self.by_key.items() if (y := bank.get(x)) is not None]
        for k, y in self.columns[x]:
            # Zero is the empty latch. Occupied output y has address y+1.
            # The store multiplexes whole values with the same enable on each bit.
            a, b = self.first.get(k, 0), self.last.get(k, 0)
            h = (1 << self.model.offset.bit_length())-1
            first, last = cell("store").run((h if a else 0, h, a, b, y+1), h)
            assert first == (a or y+1) and last == y+1
            self.first[k], self.last[k] = first, last

    def pair(self):
        if self.current not in self.first:
            return 0, 0
        return 1 << (self.first[self.current]-1), 1 << (self.last[self.current]-1)


def generate(agent, prompt):
    status, pieces = GeneratingOrder(agent).generate(prompt, False)
    parts = [prompt]+pieces if prompt else pieces
    full = agent.model.codec.delimiter.join(parts)
    return dict(prompt=prompt.decode(), generated=full[len(prompt):].decode(errors="backslashreplace"),
                emitted_units=len(pieces), status=status)


def predict(agent, best):
    k = agent.current
    if k < 0:
        return -1
    a, b = agent.pair()
    u, v = agent.policy.get(k, (1, 1))
    h = agent.high
    y, = cell("read").run((u*h, v*h, int(not a)*h, int(a == b)*h, a, b, 1 << best[k]), h)
    assert y == (1 << best[k] if not a else a if a == b else 0 if u == v else a if u else b)
    return y.bit_length()-1 if y else -2


def validation(agent, directory, info):
    start = perf_counter_ns()
    model = agent.model
    best = dict(model.db.execute("select id,best from rows"))
    records_seen = Counter()
    scores = {name:Counter() for name in ("all", "text", "whitespace_or_empty", "end")}
    examples = []
    for text in records(directory, "validation"):
        records_seen.update(rows=1, bytes=len(text))
        agent.reset()
        for unit in (*model.codec.split(text)[0], None):
            actual = 0 if unit is None else model.address.get(unit, -1)
            chosen = predict(agent, best)
            group = "end" if unit is None else "text" if unit.strip() else "whitespace_or_empty"
            for score in (scores["all"], scores[group]):
                score.update(total=1, correct=int(chosen >= 0 and chosen == actual),
                             unseen_target=int(actual < 0), missing=int(chosen == -1),
                             conflict=int(chosen == -2), wrong=int(chosen >= 0 and chosen != actual))
            if unit is not None:
                agent.advance(actual)
        if len(examples) < 3:
            matches = list(re.finditer(rb"\S+", text))
            if len(matches) > 8:
                prefix = text[:matches[7].end()]
                examples.append(dict(row=records_seen["rows"], **generate(agent, prefix)))
    for s in scores.values():
        assert s["total"] == s["correct"]+s["missing"]+s["conflict"]+s["wrong"]
    return dict(split="validation", parquet_sha256=FILES["validation"][1],
                speaker_sha256=model.receipt["model_sha256"], order_sha256=info["order_sha256"],
                reader_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                data=records_seen, next_unit=scores, examples=examples, elapsed_ns=perf_counter_ns()-start)


def main():
    parser = ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--prompt")
    which.add_argument("--validation", type=Path, metavar="DATASET_DIR")
    args = parser.parse_args()
    if not __debug__:
        sys.exit("Run with assertions enabled")
    agent, info = restore(args.checkpoint)
    if args.prompt is not None:
        result = generate(agent, args.prompt.encode())
    else:
        result = validation(agent, args.validation, info)
        with (args.checkpoint/"validation.json").open("x") as f:
            print(json.dumps(result, indent=2, sort_keys=True), file=f)
    agent.model.close()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
