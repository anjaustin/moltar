// Signed votes live on two's-complement bit planes. The reference backend
// is only for differential replay of the saved learner and inference.
#include "paths.h"

namespace direct {
using namespace dialogue;
using Key = uint64_t;
using Pins = vector<Key>;

Key sum(Key x, Key y) {
#ifdef ARITHMETIC_REPLAY
    return x+y;
#else
    Key p = x ^ y, g = x & y, bits = p;
    for (unsigned k = 1; k < 64; k <<= 1) {
        g = join_bit(g, p & (g << k));
        p &= p << k;
    }
    return bits ^ (g << 1);
#endif
}
bool better(Key x, Key y) {
    constexpr Key sign = Key(1) << 63;
#ifdef ARITHMETIC_REPLAY
    return (x ^ sign) > (y ^ sign);
#else
    Key mask = x ^ y;
    for (unsigned k = 1; k < 64; k <<= 1) mask = join_bit(mask, mask >> k);
    return any_lane((x ^ sign) & (mask ^ (mask >> 1)));
#endif
}
Key pin(Word field, Word x = 0, Word y = 0) {
    assert(field < 256 && x < (1u<<28) && y < (1u<<28));
    return Key(field)<<56 | Key(x)<<28 | y;
}
Word distance_key(Word from, Word to) {
    if (from == absent) return 0;
    if (same32(from, to)) return 1;
    return above(to, from) ? add32(1, width(sub(to, from))) : add32(34, width(sub(from, to)));
}

struct Cell { Key live = 0, total = 0; };
struct VotesBank {
    unordered_map<Key, Cell> cells;
    vector<pair<Pins, bool>> pending;
    Key score(const Pins &v) const {
        Key s = 0;
        for (Key k : v) {
            auto it = cells.find(k);
            if (it != cells.end()) s = sum(s, it->second.live);
        }
        return s;
    }
    void binary(Pins v, bool truth) {
        if (better(score(v), 0) != truth) pending.emplace_back(std::move(v), truth);
    }
    template<class F> Word choose(Word n, F features, Word answer = absent) {
        Word best = absent;
        Key peak = 0;
        for (Word j = 0; j < n; ++j) {
            Key s = score(features(j));
            if (best == absent || better(s, peak)) { best = j; peak = s; }
        }
        if (answer != absent && best != answer) {
            assert(answer < n);
            pending.emplace_back(features(answer), true);
            pending.emplace_back(features(best), false);
        }
        return best;
    }
    void close(Word remaining) {
        // A signed change on this turn participates in 'remaining'
        // post-turn snapshots. No need to visit any unchanged cell.
        for (const auto &[features, positive] : pending) {
            for (Key k : features) {
                Cell &c = cells[k];
                c.live = sum(c.live, positive ? 1 : ~Key(0));
                c.total = sum(c.total, positive ? remaining : sum(~Key(remaining), 1));
            }
        }
        pending.clear();
    }
    void save(ostream &f) const {
        vector<array<Key, 2>> weights;
        for (const auto &[k, v] : cells) weights.push_back({k, v.total});
        sort(weights.begin(), weights.end());
        dump(f, weights);
    }
    void load(istream &f) {
        vector<array<Key, 2>> weights;
        restore(f, weights);
        for (auto [k, v] : weights) cells.emplace(k, Cell{v, 0});
    }
};

struct Lexicon {
    map<Units, Word> ids;
    Text words{{}};
    Units shape{0};
    Word bind(const Units &w) {
        auto [it, fresh] = ids.emplace(w, Word(words.size()));
        if (fresh) {
            Word kind = 0;
            for (Word c : w) {
                Word x = sub(c, 1);
                kind |= x >= '0' && x <= '9' ? 1 : (x >= 'a' && x <= 'z') || x > 127 ? 2 : 4;
            }
            words.push_back(w);
            shape.push_back(kind);
        }
        return it->second;
    }
    Units encode(const Text &text) {
        Units result;
        for (const auto &s : text) result.push_back(bind(s));
        return result;
    }
    Text decode(const Units &ids_in) const {
        Text result;
        for (Word y : ids_in) result.push_back(words.at(y));
        return result;
    }
    void clear_private(size_t first) {
        while (words.size() > first) {
            ids.erase(words.back());
            words.pop_back();
            shape.pop_back();
        }
    }
};

// An answer is an ordered sequence ending at its observed END. Every
// winning sequence was itself received as an external answer. Ties keep
// the first sequence to reach that count.
struct Recall {
    map<Units, Word> stored;
    Text answers{{}};
    map<Units, Pair> winners;
    map<pair<Units, Word>, Word> counts;
    void learn(const Units &q, const Units &a) {
        auto [it, fresh] = stored.emplace(a, Word(answers.size()));
        if (fresh) answers.push_back(a);
        Units key;
        for (size_t j = 0;; ++j) {
            auto &n = counts[{key, it->second}];
            n = increment(n);
            auto &v = winners[key];
            if (above(n, v[1])) v = {it->second, n};
            if (j == q.size()) break;
            key.push_back(q[j]);
        }
    }
    Word read(const Units &q) const {
        Units key;
        Word best = 0;
        for (size_t j = 0;; ++j) {
            auto it = winners.find(key);
            if (it == winners.end()) break;
            if (!j || above(it->second[1], 1)) best = it->second[0];
            if (j == q.size()) break;
            key.push_back(q[j]);
        }
        return best;
    }
    void save(ostream &f) const {
        put(f, Word(answers.size()));
        for (const auto &a : answers) dump(f, a);
        put(f, Word(winners.size()));
        for (const auto &[k, v] : winners) { dump(f, k); put(f, v); }
    }
    void load(istream &f) {
        answers.resize(get<Word>(f));
        for (auto &a : answers) restore(f, a);
        for (Word n = get<Word>(f); n; --n) {
            Units k;
            restore(f, k);
            winners.emplace(k, get<Pair>(f));
        }
    }
};
} // namespace direct
