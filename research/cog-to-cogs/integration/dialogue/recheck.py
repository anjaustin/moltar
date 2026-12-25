"""Independent arithmetic checks on primary free replies and all four likelihoods.

Also trace access to the new connection at the first word of a reply.
This diagnostic neither trains nor chooses a response.
"""
from collections import Counter
from math import isclose
from pathlib import Path
from struct import iter_unpack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import build, digest, normalize, recorded, save, sequence
from audit import ABSENT, Evidence, leaf, readout, topic, vocabulary
from record import responses
from replay import Random, Reader, Sequence, advance, checkpoint, draw, probability, route
from verify import Cache, Index, prob, redraw, sequences, use


class Model(Reader):
    def __init__(self, b, out, task):
        coqa = task == "coqa"
        folder = out/task if coqa else build.parent(b)/"one"
        self.vocab = vocabulary(folder)
        self.ids = {s: i for i, s in enumerate(self.vocab)}
        self.words, self.letters, self.gates = checkpoint(folder)
        self.words.index()
        self.letters.index()
        self.db = Index(len(self.vocab))
        self.db.restore((folder if coqa else b/"wikitext2-sets")/"sets.bin")
        self.tree, self.kinds, self.n, self.counts = readout(out/task, self.vocab)
        self.sent = {self.ids[c] for c in ".?!"}
        self.frag = self.sent | {self.ids[c] for c in ",;:"}

    def weights(self, cache, units, members, mass):
        db = self.db
        features = [mass.bit_length()]
        for stops in (set(), self.sent, self.frag):
            scope = set()
            for word in reversed(units[1:]):
                if word in stops:
                    break
                scope.add(word)
            shared = scope.intersection(db.rows[cache.winner])
            features.extend((len(scope).bit_length(), sum(map(db.weight, shared)).bit_length()))
        features.append(len(db.succ[cache.x]).bit_length())
        k = leaf(self.tree, features)
        return [(self.n+len(self.vocab)-1)*self.counts[k][w]+self.kinds[k]*(1+self.counts[0][w])
                for w in members]


def proposal(c):
    db = c.db
    members = []
    if c.peak and isinstance(c.x, int) and c.x:
        blocked = c.seen | db.common | db.succ[c.x]
        members = [u for u in db.rows[c.winner] if u not in blocked]
    mass = sum(db.frequency[y] for y in members)
    p = [c.peak, c.winner, len(members), mass, 0, 0, 0, 0, 0, 0]
    if mass:
        for j, count in enumerate((c.peak, len(db.succ[c.x]))):
            key = mass.bit_length()+64*len(c.seen).bit_length()+4096*count.bit_length()
            p[4+j] = key
            p[6+2*j:8+2*j] = db.tables[j].get(key, (0, 0))
    return p, members


def broad(rng, weights):
    total = sum(weights)
    if total < 2**32:
        i = rng.pick(total)
    else:
        block = 2**24
        while True:
            i = rng.pick((total+block-1)//block)*block + rng.pick(block)
            if i < total:
                break
    for j, n in enumerate(weights):
        if i < n:
            return j
        i -= n
    raise AssertionError("rank")


def start(m, prompt):
    h, c, rng = Sequence(), Cache(m.db), Random(advance(1))
    for w in prompt:
        y = m.ids.get(w, w)
        h.append(y)
        c.append(y)
        rng.absorb(w)
    return h, c, rng


def replay(m, prompt, expected, trace, stats, first=ABSENT):
    h, c, rng = start(m, prompt)
    choices = used = replaced = 0
    for src, depth, text in expected:
        steps = list(route(list(m.words.offers(h.units)), h, m.gates[1], h, True))
        if first != ABSENT:
            source, d, y = 3, 0, first
            first = ABSENT
        else:
            source, d, y = draw(rng, m.words, steps, h)
        if source == d == 0:
            p, members = proposal(c)
            active = use(c, p, y)
            if active:
                y = redraw(m, c, p, members, rng, y)
            if y in members and len(members) > 1:
                choices += 1
                even = rng.pick(2) == 0
                if not active:
                    switch = even
                elif even:
                    switch = rng.pick(sum(p[6:8])+2) > p[6] or rng.pick(sum(p[8:])+2) > p[8]
                else:
                    switch = rng.pick(c.available()) < p[3]
                if switch:
                    weights = m.weights(c, h.units, members, p[3])
                    new = members[broad(rng, weights)]
                    replaced += new != y
                    used += 1
                    y = new
        literal = m.spell(rng) if source == 2 else y if isinstance(y, str) else m.vocab[y]
        assert (source, d, literal) == (src, depth, text)
        stats["free_decisions"] += 1
        if text is not None:
            u = m.ids.get(text, text)
            h.append(u)
            c.append(u)
    assert trace[1:] == (choices, used, replaced)
    stats["free_responses"] += 1


def check_mass(m, prompt, target, logged, stats):
    h, c, _ = start(m, prompt)
    for position, text in enumerate(target):
        y = m.ids.get(text, text)
        steps = list(route(list(m.words.offers(h.units)), h, m.gates[1], h, True))
        forecast = probability(m.words, steps, h, y, m.spelled(text))
        expected = [forecast]*4
        p, members = proposal(c)
        actual = next(logged)
        if c.novel(y) and members:
            total = c.available()
            u = p[3]/total
            g = prob(*p[6:8])*prob(*p[8:]) if use(c, p, y) else u
            # Directly add a changed branch to the preceding tree sum.
            reach = 1.
            for _, _, _, _, a, b in steps[:-1]:
                reach *= (b+1)/(a+b+2)
            available = reach*prob(*steps[-1][-2:])*total/len(m.words.base)
            old = m.db.frequency[y]/total
            if y in members:
                assert actual[4:] == (u, g)
                weights = m.weights(c, h.units, members, p[3])
                t = m.db.frequency[y]/p[3]
                w = weights[members.index(y)]/sum(weights)
                for j, a in enumerate((0, .5, .5-(g-u)/2, .5+(g-u)/2)):
                    expected[j] += available*(g*((1-a)*t+a*w)-old)
            else:
                expected = [forecast+available*old*((1-g)/(1-u)-1)]*4
        assert bool(actual[4]) == (y in members)
        for a, v in zip(actual[:4], expected, strict=True):
            assert isclose(a, v, rel_tol=1e-10), (a, v)
            stats["largest_relative_error"] = max(stats["largest_relative_error"], abs(v/a-1))
        stats["observations"] += 1
        if position == 0 and prompt:
            stats["first_words"] += 1
            stats["first_seen_after_marker"] += y in m.db.succ[c.x]
            stats["first_in_prefix"] += y in c.seen
            stats["first_eligible"] += bool(c.novel(y))
            stats["first_in_set"] += y in members
            stats["first_changed"] += actual[0] != actual[2]
        if text is not None:
            h.append(y)
            c.append(y)


def initial_choice(question, reply, answer, stats):
    source, depth, _ = reply[0]
    if source == 1:
        assert depth == 0
        key = "private"
    elif source == 2:
        key = "spelling"
    elif not depth:
        key = "corpus_base"
    elif depth == 1:
        key = "marker"
    elif depth > len(question)+2:
        key = "includes_passage_or_reset"
    elif any(ch.isalnum() for word in question[1-depth:] for ch in word):
        key = "question_word"
    else:
        key = "punctuation"
    stats["initial_"+key] += 1
    stats["initial_"+key+"_exact"] += normalize(" ".join(sequence(reply))) == normalize(answer)


def coqa(m, b, out, stats):
    starts = set()
    marker = m.ids["@A"]
    for row in topic.rows(out/"coqa/train.bin"):
        assert row.count(marker) == 1
        starts.add(row[row.index(marker)+1])
    assert starts == m.db.succ[marker]
    stats["distinct_initial_types"] = len(starts)
    d = out/"free/coqa-1"
    replies = responses(d/"reverse.bin")
    traces = iter_unpack("<4I", (d/"reverse.trace").read_bytes())
    probs = iter_unpack("<6d", (out/"observed/full.probs").read_bytes())
    for row in build.dataset(b, "validation"):
        free, ref = Evidence(row["story"]), Evidence(row["story"])
        for question, answer in zip(row["questions"], row["answers"]["input_text"], strict=True):
            q, a = map(build.tokens, (question, answer))
            selected, prompt = free.prompt(q)
            response, trace = next(replies), next(traces)
            assert selected == trace[0]
            replay(m, prompt, response, trace, stats)
            initial_choice(q, response, answer, stats)
            free.reply(sequence(response))
            check_mass(m, ref.prompt(q)[1], [*a, None], probs, stats)
            ref.reply(a)
    assert next(probs, None) is next(replies, None) is next(traces, None) is None


def wiki(m, b, out, stats):
    forced, free = sequences(b)
    probs = iter_unpack("<6d", (out/"observed/wiki.probs").read_bytes())
    for _, target, _ in forced:
        check_mass(m, [], target, probs, stats)
    assert next(probs, None) is None
    for kind in ("prompt", "handoff"):
        d = out/"free"/f"{kind}-1"
        traces = iter_unpack("<4I", (d/"reverse.trace").read_bytes())
        for (prompt, _, first), response, trace in zip(free, responses(d/"reverse.bin"), traces, strict=True):
            replay(m, prompt, response, trace, stats, first if kind == "handoff" else ABSENT)


def verify(task, b, out, dest):
    lock = recorded(b, out)
    m = Model(b, out, task)
    stats = Counter()
    {"coqa": coqa, "wiki": wiki}[task](m, b, out, stats)
    assert recorded(b, out) == lock
    save(dest, dict(task=task, observations=lock, reader=digest(Path(__file__)), stats=stats))
    print(task, stats, digest(dest))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB recheck.py coqa|wiki BUILD_ROOT RUN NEW_RECEIPT")
    verify(sys.argv[1], *map(Path, sys.argv[2:]))
