// Experimental reader. The sealed single-offer GEN is included without its CLI.
#include "ordered.h"

namespace sets {
using namespace gen;
using Mask = uint64_t;
using Buckets = map<Word, Votes>;

Word sub(Word a, Word b) {
    assert(a >= b);
    return add32(a, increment(~b));
}

// Parallel AND/XOR adders: a lane is a completed training row. Sparse
// indexing omits blocks of 64 rows where the key has no occurrences.
struct Block { Word index; Mask lanes; };
struct Posting {
    vector<Block> blocks;
    Word count = 0;
    void add(Word r) {
        Word i = r/64;
        if (blocks.empty() || blocks.back().index != i) blocks.push_back({i, 0});
        blocks.back().lanes |= Mask(1) << (r%64);
        count = increment(count);
    }
};

struct Potentials {
    array<Mask, 32> bits{};
    unsigned used = 0;
    // Return the strongest changed row, breaking ties by first position.
    Pair add(Block b, Word weight) {
        Mask carry = 0;
        unsigned k = 0;
        while (weight || carry) {
            assert(k < bits.size());
            Mask x = bits[k], y = (weight & 1) ? b.lanes : 0;
            bits[k++] = x ^ y ^ carry;
            carry = (x & y) ^ (carry & (x ^ y));
            weight >>= 1;
        }
        if (k > used) used = k;
        Mask live = b.lanes;
        Word best = 0;
        for (unsigned i = used; i; --i) {
            Mask ones = live & bits[i-1];
            if (ones) { live = ones; best |= Word(1) << (i-1); }
        }
        assert(live);
        return {best, 64*b.index + Word(__builtin_ctzll(live))};
    }
};

struct Corpus {
    vector<Units> rows;
    vector<Posting> index;
    vector<Word> frequency, degree, available;
    vector<Pair> edges;
    unordered_set<Address, Index> seen;
    Word nonempty = 0, total = 0;
    Buckets future, now;

    void store(const Units &distinct) {
        for (Word y : distinct) {
            if (index.size() <= y) {
                index.resize(y+1);
                frequency.resize(y+1);
                degree.resize(y+1);
            }
            index[y].add(Word(rows.size()));
        }
        if (!distinct.empty()) nonempty = increment(nonempty);
        rows.push_back(distinct);
    }
    void edge(Word x, Word y) {
        if (seen.emplace(address(x, y)).second) {
            edges.push_back({x, y});
            frequency[y] = increment(frequency[y]);
            degree[x] = increment(degree[x]);
            total = increment(total);
        }
    }
    bool known(Word x) const { return x && x < index.size() && index[x].count; }
    Word weight(Word x) const {
        return known(x) ? sub(width(nonempty), width(index[x].count)) : 0;
    }
    void save(const string &path) const {
        ofstream f(path, ios::binary);
        put(f, Word(rows.size()));
        for (const auto &r : rows) dump(f, r);
        dump(f, edges);
        for (const auto *table : {&future, &now}) {
            put(f, Word(table->size()));
            for (auto [key, votes] : *table) { put(f, key); put(f, votes); }
        }
    }
    void load(const string &path, const Table &ordered) {
        ifstream f(path, ios::binary);
        for (Word i = get<Word>(f); i; --i) {
            Units u;
            restore(f, u);
            store(u);
        }
        vector<Pair> pairs;
        restore(f, pairs);
        for (auto [x, y] : pairs) edge(x, y);
        assert(pairs.size() == edges.size());
        for (auto *table : {&future, &now}) {
            for (Word i = get<Word>(f); i; --i) {
                Word key = get<Word>(f);
                table->emplace(key, get<Votes>(f));
            }
        }
        if (f.peek() != EOF) throw runtime_error("trailing sets");
        available.resize(index.size(), total);
        for (auto [x, y] : edges) available[x] = sub(available[x], frequency[y]);
        for (Word y = 1; y < frequency.size(); ++y) assert(frequency[y] == ordered.count(0, y));
        assert(total + ordered.count(0, 0) == ordered.base.size());
    }
};

struct Forecast {
    Word peak, row, size, mass, future_key, now_key;
    Votes future, now;
};
static_assert(sizeof(Forecast) == 40);
struct OfferSet {
    Forecast p{};
    Units members;
    bool contains(Word y) const {
        return find(members.begin(), members.end(), y) != members.end();
    }
    bool trained() const {
        return (p.future.take | p.future.pass) && (p.now.take | p.now.pass);
    }
};
Votes lookup(const Buckets &table, Word key) {
    auto it = table.find(key);
    return it == table.end() ? Votes{} : it->second;
}

// GEN owns these bindings for one sequence. A repeated key still enters
// the ordered history. It cannot vote again for its own training rows.
struct KV {
    const Corpus &db;
    struct Value { const Posting *posting; Word weight; };
    unordered_map<Word, Value> cache;
    vector<Potentials> scores;
    Units order;
    Word x = 0, peak = 0, winner = absent;
    explicit KV(const Corpus &c) : db(c), scores((c.rows.size()+63)/64) {}

    void append(Word y, bool update) {
        x = y;
        if (cache.count(y)) return;
        order.push_back(y);
        Value value{db.known(y) ? &db.index[y] : nullptr, db.weight(y)};
        cache.emplace(y, value);
        if (!update || !value.weight) return;
        for (auto b : value.posting->blocks) {
            auto [q, r] = scores[b.index].add(b, value.weight);
            if (promote(q, peak, r, winner)) { peak = q; winner = r; }
        }
    }
    bool novel(Word y) const {
        return db.known(x) && db.known(y) && !cache.count(y) && !db.seen.count(address(x, y));
    }
    OfferSet latch() const {
        OfferSet offer;
        auto &p = offer.p;
        p.peak = peak;
        p.row = winner;
        if (!peak || !db.known(x)) return offer;
        for (Word y : db.rows[winner]) {
            if (novel(y) && db.weight(y)) {
                offer.members.push_back(y);
                p.mass = add32(p.mass, db.frequency[y]);
            }
        }
        if (!p.mass) return offer;
        p.size = Word(offer.members.size());
        Word group = width(p.mass) | (width(Word(order.size())) << 6);
        p.future_key = group | (width(peak) << 12);
        p.now_key = group | (width(db.degree[x]) << 12);
        p.future = lookup(db.future, p.future_key);
        p.now = lookup(db.now, p.now_key);
        return offer;
    }
    Word eligible_mass() const {
        Word result = db.available[x];
        for (Word u : order)
            if (db.known(u) && !db.seen.count(address(x, u))) result = sub(result, db.frequency[u]);
        return result;
    }
};

void credit(Votes &v, Word yes) {
    v.take = add32(v.take, yes);
    v.pass = add32(v.pass, yes ^ 1);
}
struct Pending { Word offset; OfferSet offer; };
void learn(istream &in, const string &folder) {
    Corpus db;
    ofstream log(folder+"/commits.bin", ios::binary);
    uint64_t events = 0, novel = 0, eligible = 0, future = 0, now = 0;
    auto start = Clock::now();
    while (in.peek() != EOF) {
        KV kv(db);
        Units row;
        vector<Pending> pending;
        for (;;) {
            auto s = kv.latch();
            put(log, s.p); // The row, prefix and closed corpus also identify every member.
            ++events;
            Word y = get<Word>(in);
            if (!y) break;
            if (y >= reset_prior) throw runtime_error("invalid training unit");
            if (kv.novel(y)) {
                ++novel;
                if (s.p.mass) pending.push_back({Word(row.size()), std::move(s)});
            }
            row.push_back(y);
            kv.append(y, true);
        }
        unordered_map<Word, Word> last;
        for (Word i = 0; i < row.size(); ++i) last[row[i]] = i;
        for (const auto &trial : pending) {
            const auto &s = trial.offer;
            Word eventual = 0, immediate = 0;
            for (Word u : s.members) {
                auto it = last.find(u);
                if (it != last.end()) eventual |= above(increment(it->second), trial.offset);
                immediate |= same32(row[trial.offset], u);
            }
            assert(!immediate || eventual);
            credit(db.future[s.p.future_key], eventual);
            if (eventual) credit(db.now[s.p.now_key], immediate);
            ++eligible; future += eventual; now += immediate;
        }
        db.store(kv.order);
        Word x = 0;
        for (Word y : row) { db.edge(x, y); x = y; }
    }
    auto elapsed = chrono::duration_cast<chrono::nanoseconds>(Clock::now()-start).count();
    db.save(folder+"/sets.bin");
    ofstream(folder+"/stats.json") << "{\"rows\":" << db.rows.size() << ",\"nonempty\":" << db.nonempty
        << ",\"events\":" << events << ",\"novel\":" << novel << ",\"offered\":" << eligible
        << ",\"future\":" << future << ",\"now\":" << now << ",\"tickets\":" << db.total
        << ",\"future_classes\":" << db.future.size() << ",\"now_classes\":" << db.now.size()
        << ",\"train_ns\":" << elapsed << "}\n";
}

// No additional draw until the ordinary GEN has chosen an eligible
// depth-zero ticket. Preserve its identity if it is in the chosen part.
bool take(Votes v, Random &rng) {
    return !above(rng.draw(add32(2, add32(v.take, v.pass))), increment(v.take));
}
Word partition(const KV &kv, const OfferSet &s, const Table &words, Word y, Random &rng) {
    if (!s.trained() || !kv.novel(y) || kv.eligible_mass() == s.p.mass) return y;
    bool inside = take(s.p.future, rng) && take(s.p.now, rng);
    if (inside == s.contains(y)) return y;
    if (inside) {
        Word rank = rng.draw(s.p.mass);
        for (Word u : s.members) {
            if (!above(rank, kv.db.frequency[u])) return u;
            rank = sub(rank, kv.db.frequency[u]);
        }
        throw runtime_error("missing set ticket");
    }
    for (;;) {
        Word u = words.base[rng.draw(Word(words.base.size()))-1];
        if (kv.novel(u) && !s.contains(u)) return u;
    }
}

double yes(Votes v) { return (v.take+1.)/(v.take+v.pass+2.); }
double probability(const Sequence &seq, const Route &r, const KV &kv, const OfferSet &s,
                   Word y, const Units &text) {
    if (!s.trained() || !kv.novel(y)) return seq.probability(r, y, text);
    Word total = kv.eligible_mass();
    if (s.p.mass == total) return seq.probability(r, y, text);
    assert(s.p.mass < total && r.back().node == 0 && !r.back().depth);
    double share = yes(s.p.future)*yes(s.p.now);
    double scale = s.contains(y) ? share*total/s.p.mass : (1.-share)*total/(total-s.p.mass);
    const auto &base = r.back();
    double result = yes(base.votes)*kv.db.frequency[y]*scale/base.total
                  + (1.-yes(base.votes))*seq.m.spelled_mass(text);
    // No earlier word offer can emit an unused unit on an unseen pair.
    for (size_t i = 0; i+1 < r.size(); ++i) {
        assert(!Policy::support(seq.m.words, seq.h, r[i], y));
        const auto &v = r[i].votes;
        result *= (v.pass+1.)/(v.take+v.pass+2.);
    }
    return result;
}

void run(const Model &m, const Corpus &db, istream &in, ostream &out, ostream &trace,
         const string &arm, bool scoring, Word seed) {
    bool disabled = arm == "off";
    if (!disabled && arm != "fixed" && arm != "growing") throw runtime_error("unknown arm");
    while (in.peek() != EOF) {
        Sequence seq(m, seed);
        KV kv(db);
        Units text;
        Word first = absent;
        if (!scoring) {
            first = get<Word>(in);
            while (read_unit(in, text)) {
                seq.append(text);
                if (!disabled) kv.append(seq.h.h.back(), true);
            }
        }
        Random rng = seq.prefix;
        for (;;) {
            if (scoring) rng = seq.prefix;
            auto s = disabled ? OfferSet{} : kv.latch();
            Route r;
            Choice c;
            if (first != absent) {
                c = {first, MEM, 0};
                first = absent;
            } else {
                r = seq.predict(true);
                c = sample(m.words, seq.h, r, rng);
            }
            put(trace, s.p);
            put(trace, c.unit);
            if (!disabled && c.source == CORPUS && !c.depth)
                c.unit = partition(kv, s, m.words, c.unit, rng);
            bool more = seq.emit(out, c, rng, text);
            if (scoring) {
                more = read_unit(in, text);
                Word y = more ? seq.lookup(text) : 0;
                double p = probability(seq, r, kv, s, y, text);
                assert(p > 0 && p <= 1);
                put(out, p);
            }
            if (!more) break;
            seq.append(text);
            // Every recorded eight-word prompt has nine units, including
            // the initial empty unit. Free input uses its literal boundary.
            if (!disabled) kv.append(seq.h.h.back(), arm == "growing" || (scoring && seq.h.h.size() <= 10));
        }
    }
}
} // namespace sets

int main(int argc, char **argv) {
    if (argc < 4) throw runtime_error("missing arguments");
    string mode = argv[1];
    ifstream in(argv[2], ios::binary);
    if (!in) throw runtime_error("missing input");
    if (argc == 4 && mode == "learn") {
        sets::learn(in, argv[3]);
    } else {
        if (argc != 9 || (mode != "score" && mode != "free")) throw runtime_error("bad invocation");
        gen::Model model;
        model.load(argv[3]);
        sets::Corpus db;
        db.load(argv[4], model.words);
        ofstream out(argv[5], ios::binary), trace(argv[6], ios::binary);
        sets::run(model, db, in, out, trace, argv[7], mode == "score", Word(stoul(argv[8])));
    }
}
