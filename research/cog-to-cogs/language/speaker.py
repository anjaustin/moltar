"""Byte input, sparse addressed registers and switch decisions. No task vocabulary."""
from collections import defaultdict

from gates import Gates, WIDTH, bits, locations


def separator(g, records):
    before, after, counts = defaultdict(set), defaultdict(set), {}
    for text in records:
        for b in text:
            counts[b] = g.inc(counts.get(b, 0))
        for a, b in zip(text, text[1:]):
            before[b].add(a)
            after[a].add(b)
    best = score = frequency = 0
    for b in range(256):
        if b not in counts:
            continue
        distinct = 0
        for _ in before[b]:
            for _ in after[b]:
                distinct = g.inc(distinct)
        take = g.merge(g.greater(distinct, score), g.remove(
            g.greater(counts[b], frequency), g.greater(score, distinct), 1))
        if take:
            best, score, frequency = b, distinct, counts[b]
    return best


def weak_pairs(g, records):
    left, right, pairs = {}, {}, {}
    for text in records:
        for a, b in zip(text, text[1:]):
            for bank, key in ((left, a), (right, b), (pairs, (a, b))):
                bank[key] = g.inc(bank.get(key, 0))
    cuts = set()
    for (a, b), n in pairs.items():
        if g.run("split", *bits(n, WIDTH), *bits(left[a], WIDTH), *bits(right[b], WIDTH))[0]:
            cuts.add((a, b))
    return cuts


class Codec:
    def __init__(self, g, mode, records, supplied):
        self.mode = mode
        self.delimiter = b""
        self.cuts = set()
        self.matches = set()
        if mode in ("space", "learn"):
            b = separator(g, records) if mode == "learn" else supplied
            self.delimiter = bytes([b])
            self.matches = {x for x in range(256) if g.run("eq", *bits(x, 8), *bits(b, 8))[0]}
        elif mode == "joined":
            self.cuts = weak_pairs(g, records)
        else:
            assert mode == "bytes"

    def split(self, text):
        if not text:
            return (), ()
        parts, starts, start = [], [], 0
        for i, b in enumerate(text):
            if self.delimiter:
                end = i
                cut = b in self.matches
            else:
                end = i+1
                cut = end < len(text) and (self.mode == "bytes" or (b, text[end]) in self.cuts)
            if cut:
                parts.append(text[start:end])
                start = i+1
                starts.append(start)
        return tuple(parts+[text[start:]]), tuple(starts)


class Row:
    def __init__(self):
        self.counts = {}
        self.support = {}
        self.best = 0
        self.seen = 0
        self.direct = {}
        self.transfer = {}
        self.sensors = {}

    def observe(self, g, target, active):
        self.counts[target] = g.inc(self.counts.get(target, 0))
        old = self.support.get(target, (0, 0))
        self.support[target] = g.run("observe", *old, active)

    def decide(self, g, high, repeat):
        peak = 0
        for y, n in self.counts.items():
            if g.greater(n, peak):
                self.best, peak = y, n
        if len(self.counts) > 1:
            raw = self.support if repeat else {y:(a, a) for y, (a, _) in self.support.items()}
            self.seen, self.direct = g.rules(raw, high)

    def share(self, g, alike, opposed, high):
        total = 0
        for signal in self.direct.values():
            total = g.merge(total, signal)
        for signal in self.direct.values():
            others = g.remove(total, signal, high)
            for cue in locations(signal):
                alike[cue] = g.merge(alike[cue], signal)
                opposed[cue] = g.merge(opposed[cue], others)

    def complete(self, g, partners, high, offset):
        options = {}
        direct = indirect = 0
        for target, signal in self.direct.items():
            direct = g.merge(direct, signal)
            votes = 0
            for cue in locations(signal):
                votes = g.merge(votes, partners[cue])
            options[target] = votes, votes
        _, self.transfer = g.rules(options, high, self.seen)
        for pulse in self.transfer.values():
            indirect = g.merge(indirect, pulse)
        self.sensors = dict(last=0, direct=direct >> offset,
                            transfer=g.merge(direct, indirect) >> offset)


class Speaker:
    def __init__(self, lessons, ports, mode, supplied=None, literal=False):
        """One (raw bytes, later effect mask) per record, in arrival order."""
        g = self.g = Gates(literal)
        records = [s for s, _ in lessons]
        self.codec = Codec(g, mode, records, supplied)
        self.address, self.words = {}, [None]  # reset address, also the END output
        for text in records:
            for unit in self.codec.split(text)[0]:
                if unit not in self.address:
                    self.address[unit] = len(self.words)
                    self.words.append(unit)
        self.offset = len(self.words)
        self.ports = ports
        self.high = (1 << (self.offset+ports))-1
        self.outputs = (1 << self.offset)-1
        self.rows = {}
        for text, report in lessons:
            last = retained = 0
            trace = []
            for unit in self.codec.split(text)[0]:
                target = self.address[unit]
                trace.append((last, target, retained))
                retained = g.merge(retained, 1 << target)
                last = target
            trace.append((last, 0, retained))
            # Delayed effect copied to this record's transitions only.
            assert 0 <= report < (1 << ports)
            for key, target, history in trace:
                if key not in self.rows:
                    self.rows[key] = Row()
                active = g.merge(history, report << self.offset)
                self.rows[key].observe(g, target, active)
        alike, opposed = [[0]*(self.offset+ports) for _ in range(2)]
        for row in self.rows.values():
            row.decide(g, self.high, len(records) > 2)
            row.share(g, alike, opposed, self.high)
        links = [g.remove(a, b, self.high) for a, b in zip(alike, opposed)]
        for row in self.rows.values():
            row.complete(g, links, self.high, self.offset)
        self.training = dict(g.calls)

    def storage(self):
        def ones(bank):
            return sum(bin(x).count("1") for x in bank.values())
        rows = list(self.rows.values())
        edges = sum(len(r.counts) for r in rows)
        branches = sum(len(r.direct) for r in rows)
        lanes = self.offset + self.ports
        return dict(units=self.offset-1, spelling_bytes=sum(map(len, self.address)),
                    history_bits=self.offset-1, sensor_cache_bits=2*self.ports,
                    transitions=sum(sum(r.counts.values()) for r in rows),
                    edges=edges, count_bits=WIDTH*edges, branch_edges=branches,
                    training_support_bits=2*lanes*edges, relation_scratch_bits=3*lanes*lanes,
                    eligibility_bits=2*lanes*branches,
                    direct_links=sum(ones(r.direct) for r in rows),
                    transferred_links=sum(ones(r.transfer) for r in rows),
                    separator=self.codec.delimiter.hex(), cut_pairs=len(self.codec.cuts))

    def start(self, prompt):
        last = retained = 0
        for word in self.codec.split(prompt)[0]:
            last = self.address.get(word, -1)
            if last > 0:
                retained = self.g.merge(retained, 1 << last)
        return last, retained, 0, 0

    def choose(self, state, mode, sensor):
        last, retained, known, positive = state
        if last not in self.rows:
            return -1, "missing", (), known, positive
        g, row = self.g, self.rows[last]
        requests = []
        active = 0 if mode == "last" else retained
        for port in locations(row.sensors[mode]):
            k, v = (known >> port) & 1, (positive >> port) & 1
            ask, yes = g.run("scan", k, v)
            if ask:
                value = sensor(port)
                requests.append((port, value))
                new, yes = g.run("reply", k, v, value)
                known = g.merge(known, new << port)
                positive = g.merge(positive, yes << port)
            if yes:
                active = g.merge(active, 1 << (self.offset+port))
                break

        def votes(cues):
            bus = 0
            if active:
                for y, wires in cues.items():
                    if wires and g.intersect(active, wires):
                        bus = g.merge(bus, 1 << y)
            return bus

        direct = votes(row.direct)
        transfer = votes(row.transfer) if mode == "transfer" else 0
        # Broadcast valid pins from the two sparse buses. Only the selected
        # bus enters the output latch, including its possible disagreement.
        high = self.outputs
        chosen, = g.run("select", high if direct else 0, high if transfer else 0,
                        direct, transfer, 1 << row.best, high=high)
        source = "direct" if direct else "transfer" if transfer else "frequency"
        occupied = 0
        for y in locations(chosen):
            if g.run("collide", occupied, 1)[0]:
                return -2, "conflict", tuple(requests), known, positive
            result, occupied = y, 1
        assert occupied
        return result, source, tuple(requests), known, positive

    def free(self, prompt, mode, sensor, exchange=None):
        state = self.start(prompt)
        if exchange is not None:
            state = (state[0], exchange, 0, 0)
        visited, steps, full = {}, [], prompt
        while state not in visited:
            visited[state] = len(steps)
            y, source, requests, known, positive = self.choose(state, mode, sensor)
            steps.append((y, source, requests))
            if y <= 0:
                return full, "end" if y == 0 else source, steps, None
            if prompt or len(steps) > 1:
                full += self.codec.delimiter
            full += self.words[y]
            state = (y, self.g.merge(state[1], 1 << y), known, positive)
        return full, "cycle", steps, visited[state]
