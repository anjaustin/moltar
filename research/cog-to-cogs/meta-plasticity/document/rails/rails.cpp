// Read the sealed document checkpoint. No fitting, teacher or length limit.
// The original path and switch circuits are compiled into document.h.
#include "document.h"
#include <tuple>

namespace rails {
using meta::Fabric;
using Cues = vector<Word>;

// Move only the original path into the generator's reader. predict() has
// scratch registers, but cannot see the document table or the observer.
class Path {
    Fabric path;
public:
    explicit Path(Fabric &loaded) {
        path.bank = std::move(loaded.bank);
        path.err = std::move(loaded.err);
        path.recent = std::move(loaded.recent);
        path.policy = std::move(loaded.policy);
        path.pooled = std::move(loaded.pooled);
        path.mask = meta::NO_CHALLENGES;
    }
    Word read(const Tape &history) { return path.predict(history); }
    size_t depth() const { return path.bank.depth; }
};

void remember(Cues &cues, Word x) {
    if (!x || x == absent) return;
    auto it = find(cues.begin(), cues.end(), x);
    if (it != cues.end()) cues.erase(it);
    cues.insert(cues.begin(), x);
    if (cues.size() > meta::KEPT) cues.pop_back();
}

// Instrument the same ordered competition as Fabric::predict. Only
// successful replacements enter the trace, including later reversals.
struct Win {
    Word rank, cue, before, after, visits, support, peak, cls, retain, replace;
};
static_assert(sizeof(Win) == 40);
struct Decision {
    Word local, answer;
    vector<Win> wins;
    explicit Decision(Word x): local(x), answer(x) {}

    void challenge(const Fabric &memory, Word x, const Cues &cues, bool trace) {
        if (!x || x == absent || local == absent) return;
        for (Word k = 0; k < cues.size(); ++k) {
            auto p = memory.pair_links.find(address(cues[k], x));
            if (p == memory.pair_links.end()) continue;
            Word id = p->second;
            const auto &pair = memory.pairs[id];
            if (pair.best == absent || pair.best == answer) continue;
            Word support = memory.pair_count(id, answer);
            Word cls = Word(k == 0) | (width(pair.total) << 1) | (width(support) << 7);
            const auto &s = memory.doc[cls];
            const Word take = decide(0,0,0,0, s[0],s[1],0,0, 1,1,0,0, 0,0) & 1u;
            if (trace && take)
                wins.push_back({k, cues[k], answer, pair.best, pair.total, support,
                                pair.peak, cls, s[0], s[1]});
            answer = choose(pair.best, answer, take);
        }
    }
    bool operator==(const Decision &d) const {
        return local == d.local && answer == d.answer;
    }
};

// The external clock alone advances this state. Each input is paired
// with the forecast committed before that input arrived.
struct Observer {
    Tape history{reset_pair};
    Cues cues;
    Decision next;
    explicit Observer(Path &path): next(path.read(history)) {}
    void observe(Word x, Path &path, const Fabric &memory, bool trace) {
        remember(cues, history.back()[0]);
        history.push_back({x, next.answer});
        next = Decision(path.read(history));
        next.challenge(memory, x, cues, trace);
    }
};

struct Response {
    Word status = 0;
    uint64_t entry = 0;
    vector<Word> units;
    void write(ostream &out) const {
        put(out, status);
        put(out, entry);
        dump(out, units);
    }
};

// Diagnostics only: reconnect the document readout to hypothetical inputs.
// The first x is the last real input. All subsequent x are emissions.
enum class Feed { mixed, snapshot, echo };
struct Feedback {
    const Fabric &memory;
    Cues cues;
    Feed feed;
    void advance(Word x, bool first) {
        if (feed == Feed::mixed || (feed == Feed::snapshot && first) ||
            (feed == Feed::echo && !first)) remember(cues, x);
    }
};

// Actual GEN has only a path, a private history and one boundary forecast.
// A diagnostic branch can supply a private feedback link and capture steps.
Response run(Path &path, Tape history, Word forecast, Feedback *link = nullptr,
             vector<Decision> *trace = nullptr) {
    using Key = tuple<Tape, Cues, bool>;
    map<Key, uint64_t> visited;
    Response r;
    for (;;) {
        const bool first = r.units.empty();
        Tape suffix(history.end() - min(path.depth(), history.size()), history.end());
        Key key{std::move(suffix), link ? link->cues : Cues{}, first};
        auto [at, fresh] = visited.emplace(std::move(key), r.units.size());
        if (!fresh) {
            r.status = 2;
            r.entry = at->second;
            return r;
        }
        Word x = history.back()[0];
        Decision d(first ? forecast : path.read(history));
        if (!first && link) d.challenge(link->memory, x, link->cues, trace != nullptr);
        if (!first && trace) trace->push_back(d); // first already issued by MEM
        if (!d.answer || d.answer == absent) {
            r.status = Word(d.answer == absent);
            return r;
        }
        if (link) link->advance(x, first);
        history.push_back({d.answer, d.answer});
        r.units.push_back(d.answer);
    }
}

Response generate(Path &path, const Observer &observed) {
    return run(path, observed.history, observed.next.answer);
}

// Replay the actual state before each intervention. Never use the control's
// later text as a substitute for the local decision on the mixed history.
void branches(Path &path, const Fabric &memory, const Observer &o, Word prompt,
              const Response &mixed, const vector<Decision> &trace, ostream &out) {
    Tape h = o.history;
    Cues cues = o.cues;
    bool changed = false;
    assert(trace.size() == mixed.units.size() + (mixed.status != 2));
    for (size_t j = 0; j < trace.size(); ++j) {
        const Decision &d = trace[j];
        const bool cycle = mixed.status == 2 && j >= mixed.entry;
        if (cycle && j == mixed.entry) {
            put(out, prompt); put(out, uint64_t(j)); put(out, 0u);
            run(path, h, d.local).write(out); // disconnect at entry and keep disconnected
        }
        if (d.local != d.answer && (!changed || cycle)) {
            put(out, prompt); put(out, uint64_t(j)); put(out, 1u);
            Feedback resume{memory, cues, Feed::mixed};
            run(path, h, d.local, &resume).write(out); // suppress just this decision
            changed = true;
        }
        if (j == mixed.units.size()) break;
        assert(d.answer == mixed.units[j]);
        remember(cues, h.back()[0]);
        h.push_back({d.answer, d.answer});
    }
}

void audit(Path &path, const Fabric &memory, istream &prompts, const string &folder) {
    ofstream local(folder+"/local.bin", ios::binary), split(folder+"/split.bin", ios::binary),
             late(folder+"/late.bin", ios::binary), mixed(folder+"/mixed.bin", ios::binary),
             snapshot(folder+"/snapshot.bin", ios::binary), echo(folder+"/echo.bin", ios::binary),
             log(folder+"/trace.bin", ios::binary), forks(folder+"/branches.bin", ios::binary);
    Word prompt = 0;
    while (prompts.peek() != EOF) {
        Observer o(path);
        while (Word x = get<Word>(prompts)) o.observe(x, path, memory, true);
        const Observer before = o;
        generate(path, o).write(split);
        run(path, o.history, o.next.local).write(local);
        Feedback later{memory, o.cues, Feed::mixed};
        run(path, o.history, o.next.local, &later).write(late);
        Feedback frozen{memory, o.cues, Feed::snapshot};
        run(path, o.history, o.next.answer, &frozen).write(snapshot);
        Feedback generated{memory, {}, Feed::echo};
        run(path, o.history, o.next.answer, &generated).write(echo);
        Feedback original{memory, o.cues, Feed::mixed};
        vector<Decision> trace{o.next};
        Response r = run(path, o.history, o.next.answer, &original, &trace);
        r.write(mixed);
        put(log, uint64_t(trace.size()));
        for (const auto &d : trace) {
            put(log, d.local);
            put(log, d.answer);
            dump(log, d.wins);
        }
        branches(path, memory, o, prompt++, r, trace, forks);
        assert(o.history == before.history && o.cues == before.cues && o.next == before.next);
        Decision again(path.read(o.history));
        again.challenge(memory, o.history.back()[0], o.cues, false);
        assert(again == before.next);
    }
}
} // namespace rails

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5)
        throw runtime_error("rails CHECKPOINT PROMPTS OUTPUT_FILE | rails CHECKPOINT PROMPTS NEW_FOLDER FORCED");
    ifstream prompts(argv[2], ios::binary);
    if (!prompts) throw runtime_error("missing prompts");
    meta::Fabric memory;
    memory.load(argv[1]);
    rails::Path path(memory);
    if (argc == 4) {
        ofstream out(argv[3], ios::binary);
        while (prompts.peek() != EOF) {
            rails::Observer o(path);
            while (Word x = get<Word>(prompts)) o.observe(x, path, memory, false);
            rails::generate(path, o).write(out);
        }
        return 0;
    }
    rails::audit(path, memory, prompts, argv[3]);
    // The validation continuations are opened only after every free branch.
    ifstream in(argv[4], ios::binary);
    if (!in) throw runtime_error("missing validation input");
    ofstream out(string(argv[3])+"/observed.bin", ios::binary);
    while (in.peek() != EOF) {
        rails::Observer o(path);
        for (;;) {
            put(out, o.next.local);
            put(out, o.next.answer);
            Word x = get<Word>(in);
            if (!x) break;
            o.observe(x, path, memory, false);
        }
    }
}
