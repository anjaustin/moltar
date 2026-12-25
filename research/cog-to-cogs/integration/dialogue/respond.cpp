// One frozen reader, four selection rules. The free invocation receives
// only prompts. In score mode each read follows a committed prefix.
#include "paths.h"
#include <cmath>

namespace dialogue {
enum Rule { ORIGINAL, HALF, REVERSE, FORWARD };
const array<string, 4> rules{"original", "half", "reverse", "forward"};

// One-based integer rank. For large bounds draw the two coordinates
// separately, rejecting just the unused tail of the last block.
uint64_t draw_rank(Random &r, uint64_t n) {
    if (!(n >> 32)) return r.draw(Word(n));
    assert(!(n >> 56));
    Word blocks = increment(Word((n-1) >> 24));
    for (;;) {
        Word hi = sub(r.draw(blocks), 1);
        Word lo = r.draw(1u << 24);
        Wide rank = plus_bits(Wide(hi) << 24, lo);
        if (!greater_bits(rank, n)) return uint64_t(rank);
    }
}

// The original set draw has already selected a corpus-weighted member.
// A new switch may replace it with a draw weighted by the broad reader.
bool choose_broad(Rule method, const KV &kv, const OfferSet &s, Random &rng) {
    Word total = kv.eligible_mass();
    bool coin = same32(rng.draw(2), 1);
    if (method == HALF || !s.trained() || total == s.p.mass) return coin;
    bool forward = method == FORWARD;
    if (coin) {
        bool g = take(s.p.future, rng) && take(s.p.now, rng);
        return forward ? g : !g;
    }
    bool u = !above(rng.draw(total), s.p.mass);
    return forward ? !u : u;
}

struct Reader {
    Model m;
    Corpus db;
    Broad broad;
    Reader(const string &ordered, const string &sets_path, const string &formation) {
        m.load(ordered);
        db.load(sets_path, m.words);
        broad.load(formation);
        assert(broad.vocab+1 == db.index.size() && db.index.size() == m.vocab.size());
    }
};

struct Prefix {
    Sequence seq;
    KV kv;
    Span span;
    const Broad &b;
    Prefix(const Reader &r, const Text &prompt, Word seed):
        seq(r.m, seed), kv(r.db), span(r.broad.stops), b(r.broad) {
        for (const auto &w : prompt) append(w);
    }
    void append(const Units &text) {
        seq.append(text);
        Word y = seq.h.h.back();
        kv.append(y, true);
        span.append(y);
    }
    Word broad_draw(const OfferSet &s, Random &rng) const {
        Word k = b.leaf(span.features(kv.db, s.p));
        Wide total = 0;
        vector<uint64_t> cumulative;
        for (Word w : s.members) {
            total = plus_bits(total, b.weight(k, w));
            assert(!(total >> 64));
            cumulative.push_back(uint64_t(total));
        }
        uint64_t rank = draw_rank(rng, uint64_t(total));
        for (size_t j = 0; j < s.members.size(); ++j)
            if (!greater_bits(rank, cumulative[j])) return s.members[j];
        throw runtime_error("missing broad ticket");
    }

    Text free_reply(Word first, Rule method, ostream &out, ostream &log, Word selected) {
        Random rng = seq.prefix;
        Text reply;
        Units text;
        Word offered = 0, used = 0, replaced = 0;
        for (;;) {
            auto s = kv.latch();
            Choice c;
            if (first != absent) {
                c = {first, MEM, 0};
                first = absent;
            } else {
                auto r = seq.predict(true);
                c = sample(seq.m.words, seq.h, r, rng);
            }
            if (c.source == CORPUS && !c.depth) {
                c.unit = partition(kv, s, seq.m.words, c.unit, rng);
                if (s.p.size > 1 && s.contains(c.unit)) {
                    ++offered;
                    if (method != ORIGINAL && choose_broad(method, kv, s, rng)) {
                        Word y = broad_draw(s, rng);
                        ++used;
                        replaced += y != c.unit;
                        c.unit = y;
                    }
                }
            }
            if (!seq.emit(out, c, rng, text)) break;
            append(text);
            reply.push_back(text);
        }
        put(log, array<Word, 4>{selected, offered, used, replaced});
        return reply;
    }

    // Scoring only. Keep the original route sum byte for byte and substitute
    // just the member probability under the other three forecasts.
    Text observe(istream &in, ostream &out, ostream &control) {
        Text revealed;
        for (;;) {
            auto s = kv.latch();
            auto r = seq.predict(true);
            Word k = s.p.mass ? b.leaf(span.features(kv.db, s.p)) : 0;
            Random rng = seq.prefix;
            Choice c = sample(seq.m.words, seq.h, r, rng);
            if (c.source == CORPUS && !c.depth)
                c.unit = partition(kv, s, seq.m.words, c.unit, rng);
            Units text;
            seq.emit(control, c, rng, text);
            bool more = read_unit(in, text);
            Word y = more ? seq.lookup(text) : 0;
            double p = sets::probability(seq, r, kv, s, y, text);
            put(control, p);
            array<double, 6> ps{p, p, p, p, 0., 0.};
            if (s.contains(y)) {
                assert(k && kv.novel(y) && !r.back().node);
                Word total = kv.eligible_mass();
                double u = double(s.p.mass)/total;
                double g = s.trained() && total > s.p.mass ? yes(s.p.future)*yes(s.p.now) : u;
                ps[4] = u;
                ps[5] = g;
                Wide count = 0;
                for (Word w : s.members) count = plus_bits(count, b.weight(k, w));
                assert(count && !(count >> 64));
                auto base = r.back();
                double t = double(kv.db.frequency[y])/s.p.mass;
                double word = double(b.weight(k, y))/double(uint64_t(count));
                double spelling = (1.-yes(base.votes))*seq.m.spelled_mass(text);
                double factor = yes(base.votes)*g*total/base.total;
                for (size_t j = 0; j+1 < r.size(); ++j) {
                    assert(!Policy::support(seq.m.words, seq.h, r[j], y));
                    const auto &v = r[j].votes;
                    double pass = (v.pass+1.)/(v.take+v.pass+2.);
                    factor *= pass;
                    spelling *= pass;
                }
                assert(abs(spelling+factor*t-p) <= p*1e-12);
                if (word != t) {
                    const array<double, 4> a{0., .5, (1.+u-g)/2, (1.+g-u)/2};
                    for (size_t i = 1; i < a.size(); ++i)
                        ps[i] = spelling+factor*((1.-a[i])*t+a[i]*word);
                }
            }
            for (size_t j = 0; j < rules.size(); ++j) assert(ps[j] > 0 && ps[j] <= 1);
            put(out, ps);
            if (!more) return revealed;
            append(text);
            revealed.push_back(text);
        }
    }
};

struct Run {
    Rule rule;
    string history;
    ofstream replies, log;
    Run(const string &dir, Rule method, const string &mode, const string &name):
        rule(method), history(mode), replies(dir+"/"+name+".bin", ios::binary),
        log(dir+"/"+name+".trace", ios::binary) {
        if (!log || !replies) throw runtime_error("missing output");
    }
};

void free_run(const Reader &r, istream &in, const string &dir, bool coqa, Word seed) {
    vector<Run> arms;
    for (size_t j = 0; j < rules.size(); ++j) arms.emplace_back(dir, Rule(j), "full", rules[j]);
    if (coqa) for (string mode : {"questions", "reset", "bare"})
        arms.emplace_back(dir, REVERSE, mode, mode);
    while (in.peek() != EOF) {
        if (!coqa) {
            Word first = get<Word>(in);
            const Prefix start(r, read_text(in), seed);
            for (auto &a : arms) Prefix(start).free_reply(first, a.rule, a.replies, a.log, absent);
            continue;
        }
        vector<Passage> memories(arms.size(), Passage(read_text(in)));
        while (get<Word>(in)) {
            Text q = read_text(in);
            // Only an identical, immutable initial prefix is shared. Each
            // branch gets its own generator and its own reply accumulator.
            map<Word, Prefix> prefix;
            for (size_t i = 0; i < arms.size(); ++i) {
                auto &m = memories[i];
                auto &a = arms[i];
                Word selected;
                Text prompt = m.prompt(q, a.history, selected);
                auto it = prefix.try_emplace(selected, r, prompt, seed).first;
                Text reply = Prefix(it->second).free_reply(absent, a.rule, a.replies, a.log, selected);
                m.vote(reply, m.replies);
            }
        }
    }
}

void score(const Reader &r, istream &in, const string &dir, bool coqa, const string &mode) {
    ofstream out(dir+"/"+mode+".probs", ios::binary), ctrl(dir+"/"+mode+".control", ios::binary);
    ofstream attn(dir+"/"+mode+".lines", ios::binary);
    if (!out || !ctrl || !attn) throw runtime_error("missing output");
    while (in.peek() != EOF) {
        if (!coqa) {
            Prefix(r, {}, 1).observe(in, out, ctrl);
            continue;
        }
        Passage m(read_text(in));
        while (get<Word>(in)) {
            Word selected;
            auto prompt = m.prompt(read_text(in), mode, selected);
            put(attn, selected);
            auto answer = Prefix(r, prompt, 1).observe(in, out, ctrl);
            m.vote(answer, m.replies);
        }
    }
}
} // namespace dialogue

int main(int argc, char **argv) {
    if (argc != 9) throw runtime_error("free|score coqa|wiki ORDERED SETS BROAD INPUT OUT SEED|HISTORY");
    string mode = argv[1], task = argv[2];
    ifstream in(argv[6], ios::binary);
    if (!in || (task != "coqa" && task != "wiki")) throw runtime_error("bad input");
    dialogue::Reader r(argv[3], argv[4], argv[5]);
    if (mode == "free") dialogue::free_run(r, in, argv[7], task == "coqa", Word(stoul(argv[8])));
    else if (mode == "score") dialogue::score(r, in, argv[7], task == "coqa", argv[8]);
    else throw runtime_error("unknown mode");
}
