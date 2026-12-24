// Word and spelling distributions with an optional private sequence.
#include "routing.h"

namespace gen {
// Scalars are stored as ordinal+1. Zero is a spelling stop. Excluding
// the separator and including the stop cancel in the alphabet size.
constexpr Word scalars = 0x110000-0x800;
Word uniform_symbol(Random &rng) {
    Word x = rng.draw(scalars)-1;
    x = add32(x, above(x, 32));
    return add32(x, above(x, 0xd800) << 11);
}

// A repeated suffix alone does not imply a cycle. Check the generator's
// bit state too. An append-only full private history cannot repeat.
struct States {
    map<pair<Word, Units>, uint64_t> seen;
    bool repeats(const Table &t, const Units &h, Random rng, uint64_t &entry) {
        Units suffix(h.end()-min(h.size(), size_t(t.bank.depth)), h.end());
        auto p = seen.emplace(make_pair(rng.state, std::move(suffix)), h.size()-1);
        if (p.second) return false;
        entry = p.first->second;
        return true;
    }
};

struct Model {
    Table words, letters;
    Policy corpus, history, spelling;
    vector<Units> vocab{{}}; // id 0: row END, never a spelling
    map<Units, Word> ids;

    void learn_type(istream &in, ostream &log) {
        History h;
        for (;;) {
            auto route = spelling.latch(letters, letters.path(h.h));
            dump(log, route);
            Word y = get<Word>(in);
            spelling.teach(letters, h, route, y);
            if (!y) break;
            h.h.push_back(y);
        }
        letters.close(h.h);
        vocab.emplace_back(h.h.begin()+1, h.h.end());
    }

    void train(istream &in, istream &types, const string &folder) {
        ofstream routes(folder+"/routes.bin", ios::binary), sub(folder+"/spelling.bin", ios::binary);
        uint64_t rows = 0;
        auto start = Clock::now();
        while (in.peek() != EOF) {
            History h;
            for (;;) {
                h.gather();
                Units nodes = words.path(h.h);
                Route a = corpus.latch(words, nodes), b = history.latch(words, nodes, &h);
                // The complete offers, with immutable sequence and bank
                // addresses, precede the next external input on the clock.
                dump(routes, a);
                dump(routes, b);
                Word y = get<Word>(in);
                corpus.teach(words, h, a, y);
                history.teach(words, h, b, y);
                if (!y) break;
                h.append(y);
            }
            words.close(h.h);
            for (Word y : h.h) {
                if (y == vocab.size()) learn_type(types, sub);
                assert(y < vocab.size());
            }
            ++rows;
        }
        assert(types.peek() == EOF);
        auto ns = chrono::duration_cast<chrono::nanoseconds>(Clock::now()-start).count();
        ofstream out(folder+"/model.bin", ios::binary);
        words.save(out); letters.save(out);
        corpus.save(out); history.save(out); spelling.save(out);
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage)) throw runtime_error("getrusage");
        ofstream stats(folder+"/stats.json");
        stats << "{\"rows\":" << rows << ",\"events\":" << words.truth.size()-1
              << ",\"types\":" << vocab.size()-1 << ",\"spelling_events\":" << letters.truth.size()-1
              << ",\"word_gates\":" << corpus.gates.size() << ",\"history_gates\":" << history.gates.size()
              << ",\"spelling_gates\":" << spelling.gates.size()
              << ",\"peak_rss\":" << usage.ru_maxrss << ",\"train_ns\":" << ns << "}\n";
    }

    void load(const string &folder) {
        ifstream in(folder+"/model.bin", ios::binary), types(folder+"/types.bin", ios::binary);
        if (!in || !types) throw runtime_error("missing checkpoint");
        words.load(in); letters.load(in);
        corpus.load(in); history.load(in); spelling.load(in);
        if (in.peek() != EOF) throw runtime_error("trailing model bytes");
        while (types.peek() != EOF) {
            Units s;
            while (Word x = get<Word>(types)) s.push_back(x);
            ids.emplace(s, Word(vocab.size()));
            vocab.push_back(std::move(s));
        }
        assert(ids.size()+1 == vocab.size());
    }

    double spelled_mass(const Units &s) const {
        History h;
        double p = 1.;
        for (size_t i = 0; i <= s.size(); ++i) {
            Word y = i < s.size() ? s[i] : 0;
            auto r = spelling.latch(letters, letters.path(h.h));
            p *= mass(letters, h, r, y, 1./scalars);
            h.h.push_back(y);
        }
        return p;
    }

    Units spell(Random &rng) const {
        History h;
        States states;
        uint64_t entry;
        for (;;) {
            if (states.repeats(letters, h.h, rng, entry))
                throw runtime_error("repeated spelling state");
            auto r = spelling.latch(letters, letters.path(h.h));
            Word x = sample(letters, h, r, rng).unit;
            if (x == absent) x = uniform_symbol(rng);
            if (!x) return Units(h.h.begin()+1, h.h.end());
            h.h.push_back(x);
        }
    }
};

// A generated or observed out-of-vocabulary spelling can be bound again
// in the same sequence. Nothing here changes Model or the MEM observer.
struct Sequence {
    const Model &m;
    History h;
    map<Units, Word> extra;
    vector<Units> added;
    Random prefix;
    Sequence(const Model &model, Word seed): m(model), prefix{advance32(seed)} {}

    Word lookup(const Units &s) const {
        auto it = m.ids.find(s);
        if (it != m.ids.end()) return it->second;
        auto p = extra.find(s);
        return p == extra.end() ? absent : p->second;
    }
    const Units &text(Word y) const {
        return y < m.vocab.size() ? m.vocab[y] : added.at(y-m.vocab.size());
    }
    void append(const Units &s) {
        Word y = lookup(s);
        if (y == absent) {
            y = Word(m.vocab.size()+added.size());
            extra.emplace(s, y);
            added.push_back(s);
        }
        h.append(y);
        prefix.absorb(s);
    }
    Route predict(bool use_history) {
        auto path = m.words.path(h.h);
        if (!use_history) return m.corpus.latch(m.words, path);
        h.gather();
        return m.history.latch(m.words, path, &h);
    }
    double probability(const Route &r, Word y, const Units &s) const {
        // A spelling stop is the empty unit; it cannot produce row END.
        return mass(m.words, h, r, y, y ? m.spelled_mass(s) : 0.);
    }
    bool emit(ostream &out, Choice c, Random &rng, Units &s) const {
        put(out, c.source);
        put(out, c.depth);
        if (!c.unit) { put(out, 0u); return false; }
        s = c.source == SPELL ? m.spell(rng) : text(c.unit);
        put(out, Word(s.size()+1));
        for (Word x : s) put(out, x);
        return true;
    }
};

// Length+1 then scalar+1 values. Zero length is the external row boundary.
bool read_unit(istream &in, Units &s) {
    Word n = get<Word>(in);
    s.clear();
    if (!n) return false;
    for (Word j = 1; j < n; ++j) s.push_back(get<Word>(in));
    return true;
}

void score(const Model &m, istream &in, ostream &out, bool use_history, Word seed) {
    while (in.peek() != EOF) {
        Sequence row(m, seed);
        for (;;) {
            Route r = row.predict(use_history);
            Random draw = row.prefix;
            Units s;
            row.emit(out, sample(m.words, row.h, r, draw), draw, s);
            bool more = read_unit(in, s);
            Word y = more ? row.lookup(s) : 0;
            double p = row.probability(r, y, s);
            assert(p > 0 && p <= 1);
            put(out, p);
            if (!more) break;
            row.append(s);
        }
    }
}

void generate(const Model &m, istream &in, ostream &out, bool use_history, Word seed) {
    while (in.peek() != EOF) {
        Word first = get<Word>(in);
        Sequence row(m, seed);
        Units s;
        while (read_unit(in, s)) row.append(s);
        Random draw = row.prefix;
        States states;
        for (;;) {
            Choice c;
            if (first != absent) {
                c = {first, MEM, 0};
                first = absent;
            } else {
                uint64_t entry;
                if (!use_history && states.repeats(m.words, row.h.h, draw, entry))
                    throw runtime_error("repeated corpus state");
                Route r = row.predict(use_history);
                c = sample(m.words, row.h, r, draw);
            }
            if (!row.emit(out, c, draw, s)) break;
            row.append(s);
        }
    }
}
} // namespace gen

int main(int argc, char **argv) {
    if (argc != 4 && argc != 7)
        throw runtime_error("train RUN TAPE | free|score RUN INPUT OUTPUT corpus|history SEED");
    string mode = argv[1], folder = argv[2];
    ifstream in(argv[3], ios::binary);
    if (!in) throw runtime_error("missing input");
    gen::Model model;
    if (mode == "train" && argc == 4) {
        ifstream types(folder+"/types.bin", ios::binary);
        if (!types) throw runtime_error("missing training spellings");
        model.train(in, types, folder);
        return 0;
    }
    if (argc != 7 || (string(argv[5]) != "history" && string(argv[5]) != "corpus"))
        throw runtime_error("bad GEN invocation");
    model.load(folder);
    ofstream out(argv[4], ios::binary);
    if (!out) throw runtime_error("cannot write output");
    Word seed = Word(stoul(argv[6]));
    bool history = string(argv[5]) == "history";
    if (mode == "free") gen::generate(model, in, out, history, seed);
    else if (mode == "score") gen::score(model, in, out, history, seed);
    else throw runtime_error("unknown mode");
}
