// The archived single-offer GEN, with the bit-plane set reader and its switch cells.
#include "sealed.h"
#include <set>

namespace dialogue {
using namespace sets;
using Text = vector<Units>;
using Keys = array<uint8_t, 8>;
using Stops = array<Word, 6>;
using Wide = __uint128_t;

Units literal(const string &s) {
    Units result;
    for (unsigned char c : s) result.push_back(c+1u);
    return result;
}

Text read_text(istream &in) {
    Text t;
    Units u;
    while (read_unit(in, u)) t.push_back(u);
    return t;
}

// A posting is per distinct word per sentence. External and private
// histories have separate accumulators; neither can write the passage.
struct Passage {
    vector<Text> lines;
    map<Units, Units> postings;
    Units questions, replies;
    explicit Passage(const Text &story) {
        const set<Units> stops{literal("."), literal("?"), literal("!")};
        Text line;
        for (const auto &w : story) {
            line.push_back(w);
            if (stops.count(w)) { lines.push_back(line); line.clear(); }
        }
        if (!line.empty()) lines.push_back(line);
        for (Word i = 0; i < lines.size(); ++i)
            for (const auto &w : set<Units>(lines[i].begin(), lines[i].end()))
                postings[w].push_back(i);
        questions.resize(lines.size());
        replies.resize(lines.size());
    }
    void vote(const Text &text, Units &scores) const {
        for (const auto &w : set<Units>(text.begin(), text.end())) {
            auto it = postings.find(w);
            if (it == postings.end()) continue;
            Word weight = sub(width(Word(lines.size())), width(Word(it->second.size())));
            for (Word i : it->second) scores[i] = add32(scores[i], weight);
        }
    }
    Text prompt(const Text &q, const string &history, Word &selected) {
        for (auto &n : questions) n = (history == "full" || history == "questions") ? n >> 1 : 0;
        for (auto &n : replies) n = history == "full" ? n >> 1 : 0;
        vote(q, questions);
        Word peak = 0;
        selected = absent;
        if (history != "bare") for (Word i = 0; i < lines.size(); ++i) {
            Word v = add32(questions[i], replies[i]);
            if (above(v, peak)) { selected = i; peak = v; }
        }
        Text p;
        if (selected != absent) p = lines[selected];
        p.push_back(literal("@Q"));
        p.insert(p.end(), q.begin(), q.end());
        p.push_back(literal("@A"));
        return p;
    }
};

// Carry and shift networks for the wider integer products used by the
// split comparisons and the exact conditional ticket distribution.
Wide plus_bits(Wide x, Wide y) {
    while (y) {
        Wide carry = x & y;
        x ^= y;
        y = carry << 1;
    }
    return x;
}
Wide product(Wide x, Wide y) {
    Wide p = 0;
    while (y) {
        if (y & 1) p = plus_bits(p, x);
        x <<= 1;
        y >>= 1;
    }
    return p;
}
bool greater_bits(Wide x, Wide y) {
    Wide mask = x ^ y;
    for (unsigned k = 1; k < 128; k <<= 1) mask |= mask >> k;
    return (x & (mask ^ (mask >> 1))) != 0;
}

struct Span {
    Stops stops;
    unordered_set<Word> sentence, fragment;
    explicit Span(Stops s): stops(s) {}
    Word boundary(Word y) const {
        for (Word i = 0; i < stops.size(); ++i)
            if (same32(stops[i], y)) return i < 3 ? 1 : 2;
        return 3;
    }
    void append(Word y) {
        Word b = boundary(y);
        if (b == 1) sentence.clear(); else sentence.insert(y);
        if (b <= 2) fragment.clear(); else fragment.insert(y);
    }
    Keys features(const Corpus &db, const sets::Forecast &p) const {
        assert(p.mass);
        Word s = 0, f = 0;
        for (Word y : db.rows[p.row]) {
            if (sentence.count(y)) s = add32(s, db.weight(y));
            if (fragment.count(y)) f = add32(f, db.weight(y));
        }
        return {uint8_t(p.future_key & 63), uint8_t((p.future_key >> 6) & 63),
                uint8_t(p.future_key >> 12), uint8_t(width(Word(sentence.size()))),
                uint8_t(width(s)), uint8_t(width(Word(fragment.size()))),
                uint8_t(width(f)), uint8_t(p.now_key >> 12)};
    }
};

struct Broad {
    Stops stops{};
    array<Pair, 16> nodes{}; // field+1 and inclusive cut; 0 means leaf
    array<Units, 32> count; // 0 is the global table
    array<Word, 32> kinds{};
    Word cases = 0, vocab = 0;

    Word leaf(const Keys &x) const {
        Word k = 1;
        while (k < nodes.size() && nodes[k][0]) {
            auto [field, cut] = nodes[k];
            k = (k << 1) | above(x[field-1], cut);
        }
        return k;
    }
    uint64_t weight(Word k, Word y) const {
        assert(y && y <= vocab && kinds[k]);
        Wide value = plus_bits(product(count[k][y], add32(cases, vocab)),
                               product(kinds[k], increment(count[0][y])));
        assert(value && !(value >> 64));
        return uint64_t(value);
    }
    void save(const string &dir) const {
        ofstream out(dir+"/broad.bin", ios::binary);
        put(out, stops); put(out, nodes); put(out, kinds); put(out, cases); put(out, vocab);
        for (const auto &v : count) dump(out, v);
    }
    void load(const string &dir) {
        ifstream in(dir+"/broad.bin", ios::binary);
        stops = get<Stops>(in); nodes = get<decltype(nodes)>(in); kinds = get<decltype(kinds)>(in);
        cases = get<Word>(in); vocab = get<Word>(in);
        for (auto &v : count) restore(in, v);
        if (in.peek() != EOF) throw runtime_error("extra broad counts");
    }
};
} // namespace dialogue
