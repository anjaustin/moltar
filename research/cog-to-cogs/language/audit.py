"""Arithmetic reconstruction for checks only. No gate or environment imports."""
from collections import Counter, defaultdict
from itertools import accumulate


def indices(n):
    return {i for i, bit in enumerate(bin(n)[:1:-1]) if bit == "1"}


def packed(items):
    return sum(2**i for i in items)


class Reference:
    def __init__(self, model, lessons, ports, mode, supplied):
        texts = [s for s, _ in lessons]
        self.mode = mode
        self.sep = b""
        self.cuts = set()
        if mode == "learn":
            counts = Counter(b"".join(texts))
            adjacent = {p for s in texts for p in zip(s, s[1:])}
            def rank(b):
                prev = sum(y == b for _, y in adjacent)
                nxt = sum(x == b for x, _ in adjacent)
                return prev*nxt, counts[b], -b
            self.sep = bytes([max(counts, key=rank)])
        if mode == "space":
            self.sep = bytes([supplied])
        if mode == "joined":
            count = Counter(p for s in texts for p in zip(s, s[1:]))
            outgoing = Counter(b"".join(s[:-1] for s in texts))
            incoming = Counter(b"".join(s[1:] for s in texts))
            self.cuts = {(x, y) for (x, y), n in count.items()
                         if n*2 <= min(outgoing[x], incoming[y])}
        assert self.sep == model.codec.delimiter and self.cuts == model.codec.cuts
        words = [self.split(text, model) for text in texts]
        self.vocab = list(dict.fromkeys(w for record in words for w in record))
        self.ids = {w:i+1 for i, w in enumerate(self.vocab)}
        self.offset = len(self.vocab)+1
        assert model.words == [None]+self.vocab and model.address == self.ids
        self.frequency = defaultdict(Counter)
        self.cues = defaultdict(lambda: defaultdict(Counter))
        for record, (_, later) in zip(words, lessons):
            prefix = {self.offset+i for i in indices(later)}
            key = 0
            for word in (*record, None):
                y = self.ids.get(word, 0)
                self.frequency[key][y] += 1
                for x in prefix:
                    self.cues[key][x][y] += 1
                prefix.add(y)
                key = y

        self.by_key, self.transfers, self.default = {}, {}, {}
        patterns = defaultdict(dict)
        assert set(model.rows) == set(self.frequency)
        for key, counts in self.frequency.items():
            row = model.rows[key]
            self.default[key] = max(counts, key=counts.get)
            assert row.counts == counts and row.best == self.default[key]
            direct = {}
            raw = self.cues[key]
            for x, observed in raw.items():
                if len(counts) < 2 or len(observed) != 1:
                    continue
                y = next(iter(observed))
                if observed[y] >= 2 or len(lessons) == 2:
                    direct[x] = y
                    patterns[x][key] = y
            self.by_key[key] = direct
            # Transpose the count table to check the two saturation registers.
            support = defaultdict(set)
            twice = defaultdict(set)
            for x, observed in raw.items():
                for y, n in observed.items():
                    support[y].add(x)
                    if n > 1:
                        twice[y].add(x)
            assert row.support == {y:(packed(support[y]), packed(twice[y])) for y in counts}
        partners = defaultdict(set)
        for a, pa in patterns.items():
            for b, pb in patterns.items():
                common = pa.keys() & pb.keys()
                if common and all(pa[k] == pb[k] for k in common):
                    partners[a].add(b)
        self.sensors = {}
        for key, direct in self.by_key.items():
            transfer = {}
            for x in patterns.keys() - self.cues[key].keys():
                labels = {direct[b] for b in partners[x] & direct.keys()}
                if len(labels) == 1:
                    transfer[x] = labels.pop()
            self.transfers[key] = transfer
            row = model.rows[key]
            for bank, expected in ((row.direct, direct), (row.transfer, transfer)):
                pairs = {(x, y) for y, signal in bank.items() for x in indices(signal)}
                assert pairs == set(expected.items())
            d = {x-self.offset for x in direct if x >= self.offset}
            t = {x-self.offset for x in transfer if x >= self.offset}
            self.sensors[key] = {"last":[], "direct":sorted(d), "transfer":sorted(d | t)}
            assert row.sensors == {k:packed(v) for k, v in self.sensors[key].items()}
            assert all(0 <= i < ports for i in d | t)
        self.checks = 0

    def split(self, text, model):
        if not text:
            return ()
        if self.sep:
            words = tuple(text.split(self.sep))
        else:
            starts = [0]+[i for i in range(1, len(text))
                          if self.mode == "bytes" or (text[i-1], text[i]) in self.cuts]
            words = tuple(text[i:j] for i, j in zip(starts, starts[1:]+[len(text)]))
        lengths = [len(w)+len(self.sep) for w in words]
        assert model.codec.split(text) == (words, tuple(accumulate(lengths[:-1])))
        return words

    def choice(self, key, history, mode, answers, port_values):
        self.checks += 1
        if key not in self.frequency:
            return -1, "missing", ()
        active = set() if mode == "last" else set(history)
        reads = []
        for i in self.sensors[key][mode]:
            if i not in answers:
                answers[i] = int(i in port_values)
                reads.append((i, answers[i]))
            if answers[i]:
                active.add(self.offset+i)
                break
        for source, table in (("direct", self.by_key), ("transfer", self.transfers)):
            if source == "transfer" and mode != "transfer":
                break
            choices = {table[key][x] for x in active & table[key].keys()}
            if len(choices) > 1:
                return -2, "conflict", tuple(reads)
            if choices:
                return choices.pop(), source, tuple(reads)
        return self.default[key], "frequency", tuple(reads)

    def check_free(self, model, prompt, mode, goal, exchange, result):
        record = self.split(prompt, model)
        history = {self.ids[w] for w in record if w in self.ids}
        key = self.ids.get(record[-1], -1) if record else 0
        assert model.start(prompt) == (key, packed(history), 0, 0)
        if exchange is not None:
            history = indices(exchange)
        answers, seen, emitted, ports = {}, {}, list(record), indices(goal)
        full, status, steps, cycle = result
        for i, actual in enumerate(steps):
            state = key, frozenset(history), frozenset(answers.items())
            assert state not in seen
            seen[state] = i
            y, source, reads = self.choice(key, history, mode, answers, ports)
            assert actual == (y, source, reads)
            if y <= 0:
                assert i == len(steps)-1 and cycle is None
                assert status == ("end" if y == 0 else source)
                break
            history.add(y)
            key = y
            emitted.append(self.vocab[y-1])
        else:
            state = key, frozenset(history), frozenset(answers.items())
            assert status == "cycle" and seen[state] == cycle
        assert self.sep.join(emitted) == full
