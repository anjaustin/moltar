"""Recording, checks and scoring. Expected text never enters Speaker."""
from collections import Counter
from hashlib import sha256
import json

from audit import Reference
from speaker import Speaker


MODES = ("learn", "space", "joined", "bytes")
ARMS = ("last", "direct", "transfer")


def line(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n").encode()


class Ledger:
    def __init__(self, sink):
        self.sink, self.hash = sink, sha256()
        self.events, self.work = Counter(), Counter()
        self.checks = 0

    def record(self, event, *data):
        raw = line([event, *data])
        self.hash.update(raw)
        if self.sink is not None:
            self.sink.write(raw)
        self.events[event] += 1

    def summary(self):
        return dict(events=self.events, arithmetic_decisions=self.checks,
                    gate_calls=self.work, sha256=self.hash.hexdigest())


def add_pair(counts, correct):
    assert len(correct) == 2
    counts["pairs"] += 1
    counts["complete_pairs"] += all(correct)


def common(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


class Fit:
    def __init__(self, ledger, name, lessons, mode, ports=0, table=bytes(range(256)), literal=False):
        self.ledger, self.mode, self.table = ledger, mode, table
        self.name = name
        raw = [(self.encode(s), report) for s, report in lessons]
        given = table[32] if mode == "space" else None
        self.trained = {s for s, _ in raw}
        ledger.record("fit", name, mode, ports, given, [(s.hex(), x) for s, x in raw])
        self.model = Speaker(raw, ports, mode, given, literal)
        self.ref = Reference(self.model, raw, ports, mode, given)
        self.learning = self.boundaries([s for s, _ in lessons])

    def encode(self, text):
        if self.mode == "joined":
            text = text.replace(b" ", b"")
        return text.translate(self.table)

    def boundaries(self, texts):
        counts = Counter()
        for text in texts:
            target = {i+1 for i, b in enumerate(text) if b == 32}
            if self.mode == "joined":
                target = {i-n for n, i in enumerate(sorted(target), 1)}
            _, starts = self.model.codec.split(self.encode(text))
            predicted = set(starts)
            counts.update(records=1, exact=int(target == predicted), hit=len(target & predicted),
                          extra=len(predicted-target), missed=len(target-predicted))
        return counts

    def finish(self):
        g = self.model.g
        self.ledger.work.update(g.calls)
        self.ledger.checks += self.ref.checks
        return dict(storage=self.model.storage(), training=self.model.training,
                    literal_lanes=g.lanes, literal_unique=len(g.probes),
                    training_boundaries=self.learning, decisions=self.ref.checks,
                    inference=dict(g.calls-Counter(self.model.training)))

    def free(self, key, arm, prompt, expected, counts, goal=0, exchange=None):
        prefix = self.encode(prompt)
        donor = None
        if exchange is not None:
            donor = self.model.start(self.encode(exchange))[1]
        reads = []
        def sensor(port):
            assert 0 <= port < self.model.ports and port not in reads
            reads.append(port)
            return (goal >> port) & 1
        out = self.model.free(prefix, arm, sensor, donor)
        self.ref.check_free(self.model, prefix, arm, goal, donor, out)
        full, status, steps, start = out
        assert reads == [p for _, _, asked in steps for p, _ in asked]
        target = self.encode(expected)
        end = status == "end"
        correct = end and full == target
        self.ledger.record("free", self.name, key, arm, prefix.hex(), goal, donor,
                           target.hex(), full.hex(), status, start, steps)
        counts.update(cases=1, correct=int(correct), wrong_end=int(end and not correct),
                      new_end=int(end and full not in self.trained),
                      copied=int(end and full in self.trained),
                      unseen_target=int(target not in self.trained), reads=len(reads))
        counts[status] += 1
        counts.update("via_"+source for _, source, _ in steps)
        return correct, full, status, steps, start

    def forced(self, key, arm, text, counts):
        raw = self.encode(text)
        units = self.ref.split(raw, self.model)
        last = retained = 0
        past = set()
        steps = []
        for unit in (*units, None):
            target = 0 if unit is None else self.ref.ids.get(unit, -1)
            y, source, reads, known, positive = self.model.choose((last, retained, 0, 0), arm, None)
            assert not (known or positive or reads)
            assert (y, source, reads) == self.ref.choice(last, past, arm, {}, set())
            hit = y >= 0 and y == target
            counts.update(transitions=1, hits=int(hit), end_targets=int(target == 0),
                          end_hits=int(hit and target == 0), unknown_target=int(target < 0),
                          wrong=int(y >= 0 and not hit))
            counts[source] += 1
            steps.append((target, y, source))
            last = target
            if target > 0:
                past.add(target)
                retained = self.model.g.merge(retained, 1 << target)
        self.ledger.record("forced", self.name, key, arm, raw.hex(), steps)
