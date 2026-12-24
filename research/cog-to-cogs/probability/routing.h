// The original split-on-disagreement bank and compiled switch primitives.
#include "local.h"
#include "court.h"
#include "draw.h"
#include <unordered_set>

namespace gen {
using Units = vector<Word>;

struct Random {
    Word state;
    Word draw(Word n) {
        assert(n);
        Word rank;
        do {
            state = advance32(state);
            rank = ticket(state, n);
        } while (!rank);
        return rank; // one-based
    }
    void absorb(const Units &spelling) {
        for (Word x : spelling) state = advance32(state ^ x);
        state = advance32(state); // zero separates words
    }
};

// Corpus and spelling banks train only at sequence boundaries. The zero
// order list has one ticket for each distinct (predecessor, outcome).
struct Table {
    Bank bank{0};
    Tape tape{reset_pair};
    Units truth{absent}, types{0}, base;
    RAM frequency;
    vector<Units> tickets; // inference index, reconstructed from counts

    void index(size_t first, bool frozen) {
        types.resize(bank.cells.size());
        if (frozen) tickets.resize(bank.cells.size());
        for (size_t i = first; i < bank.edges.size(); ++i) {
            const Edge &e = bank.edges[i];
            types[e.cell] = increment(types[e.cell]);
            if (!bank.cells[e.cell].parent) {
                base.push_back(e.target);
                auto &n = frequency[e.target];
                n = increment(n);
            }
            if (frozen) {
                bank.counters.emplace(address(e.cell, e.target), Word(i));
                auto &v = tickets[e.cell];
                v.insert(v.end(), e.count, e.target);
            }
        }
        types[0] = Word(frequency.size());
        if (frozen) {
            assert(bank.counters.size()+1 == bank.edges.size());
            for (size_t i = 1; i < tickets.size(); ++i)
                assert(tickets[i].size() == bank.totals[i]);
        }
    }

    void close(const Units &h) {
        assert(!h.empty() && h.front() == 0);
        const size_t first = bank.edges.size();
        for (size_t i = 0; i < h.size(); ++i) {
            tape.push_back(i ? Pair{h[i], absent} : reset_pair);
            truth.push_back(i+1 < h.size() ? h[i+1] : 0);
            bank.previous.push_back(0);
            bank.observe(tape, truth, Word(tape.size()-1), 0, 1);
        }
        index(first, false);
    }

    Word count(Word node, Word y) const {
        if (!node) {
            auto it = frequency.find(y);
            return it == frequency.end() ? 0 : it->second;
        }
        auto it = bank.counters.find(address(node, y));
        return it == bank.counters.end() ? 0 : bank.edges[it->second].count;
    }

    Units path(const Units &h) const {
        Units nodes{0};
        for (auto it = h.rbegin(); it != h.rend(); ++it) {
            auto found = bank.links.find(address(nodes.back(), *it));
            if (found == bank.links.end()) break;
            nodes.push_back(found->second);
            if (!bank.cells[nodes.back()].split) break;
        }
        return nodes;
    }

    void save(ostream &out) const {
        put(out, bank.depth);
        dump(out, bank.cells);
        dump(out, bank.totals);
        dump(out, bank.edges);
        dump(out, bank.previous);
    }
    void load(istream &in) {
        bank.depth = get<Word>(in);
        restore(in, bank.cells);
        restore(in, bank.totals);
        restore(in, bank.edges);
        restore(in, bank.previous);
        bank.links.reserve(bank.cells.size());
        bank.counters.reserve(bank.edges.size());
        for (Word i = 1; i < bank.cells.size(); ++i) {
            const auto &c = bank.cells[i];
            bank.links.emplace(address(c.parent, c.input), i);
        }
        index(1, true);
    }
};

// The only sequence GEN can advance. Positions refer to this sequence
// alone. Each match supplies an earlier successor, including overlaps.
struct History {
    Units h{0};
    unordered_map<Word, Units> positions;
    vector<Units> matches;
    void append(Word y) {
        assert(y && y != absent && h.size() < reset_prior);
        positions[y].push_back(Word(h.size()));
        h.push_back(y);
    }
    void gather() {
        matches.clear();
        if (h.size() == 1) return;
        matches.emplace_back(h.begin()+1, h.end());
        const size_t last = h.size()-1;
        for (Word j : positions.at(h.back())) {
            if (j == last) break;
            for (size_t d = 1; d <= j && same32(h[j+1-d], h[last+1-d]); ++d) {
                if (d == matches.size()) matches.emplace_back();
                matches[d].push_back(h[j+1]);
            }
        }
    }
};

struct Votes { Word take = 0, pass = 0; };
struct Offer {
    Word depth, node, total, cls;
    Votes votes;
};
static_assert(sizeof(Offer) == 24);
using Route = vector<Offer>;

struct Policy {
    map<Word, Votes> gates;
    void offer(Route &r, Word d, Word node, Word n, Word kinds, bool peer) const {
        assert(n && kinds && kinds <= n);
        Word cls = width(d) | (width(n) << 6) | (width(kinds) << 12)
                 | (Word(node == absent) << 18) | (Word(peer) << 19);
        auto it = gates.find(cls);
        r.push_back({d, node, n, cls, it == gates.end() ? Votes{} : it->second});
    }
    Route latch(const Table &t, const Units &nodes, const History *history = nullptr) const {
        Route r;
        const size_t levels = history ? history->matches.size() : 0;
        for (size_t i = max(nodes.size(), levels); i; --i) {
            Word d = Word(i-1);
            bool global = d < nodes.size() && (d || !t.base.empty());
            if (d < levels) {
                const Units &v = history->matches[d];
                Word kinds = d ? Word(unordered_set<Word>(v.begin(), v.end()).size())
                               : Word(history->positions.size());
                offer(r, d, absent, Word(v.size()), kinds, global);
            }
            if (global) {
                Word id = nodes[d];
                Word n = id ? t.bank.totals[id] : Word(t.base.size());
                offer(r, d, id, n, t.types[id], d < levels);
            }
        }
        return r;
    }
    static Word support(const Table &t, const History &h, const Offer &o, Word y) {
        if (o.node != absent) return t.count(o.node, y);
        Word n = 0;
        for (Word unit : h.matches[o.depth])
            if (same32(unit, y)) n = increment(n);
        return n;
    }
    void teach(const Table &t, const History &h, const Route &r, Word y) {
        for (const Offer &o : r) {
            Word hit = above(support(t, h, o, y), 0);
            Votes &v = gates[o.cls];
            v.take = add32(v.take, hit);
            v.pass = add32(v.pass, 1u ^ hit);
            if (hit) break;
        }
    }
    void save(ostream &out) const {
        put(out, uint64_t(gates.size()));
        for (auto [key, v] : gates) { put(out, key); put(out, v); }
    }
    void load(istream &in) {
        for (uint64_t i = get<uint64_t>(in); i; --i) {
            Word key = get<Word>(in);
            gates.emplace(key, get<Votes>(in));
        }
    }
};

enum : Word { CORPUS, PRIVATE, SPELL, MEM };
struct Choice { Word unit, source, depth; };

Choice sample(const Table &t, const History &h, const Route &r, Random &rng) {
    for (const Offer &o : r) {
        Word yes = increment(o.votes.take), no = increment(o.votes.pass);
        if (above(rng.draw(add32(yes, no)), yes)) continue;
        const Units &v = o.node == absent ? h.matches[o.depth] : o.node ? t.tickets[o.node] : t.base;
        assert(v.size() == o.total);
        Word y = v[rng.draw(o.total)-1];
        return {y, o.node == absent ? PRIVATE : CORPUS, o.depth};
    }
    return {absent, SPELL, 0};
}

// Logging only, after the answer and route have been committed. A word
// can be reached in more than one way. Sum over all of them.
double mass(const Table &t, const History &h, const Route &r, Word y, double tail) {
    for (auto it = r.rbegin(); it != r.rend(); ++it) {
        double yes = it->votes.take+1., no = it->votes.pass+1.;
        double p = double(Policy::support(t, h, *it, y))/it->total;
        tail = (yes*p + no*tail)/(yes+no);
    }
    return tail;
}
} // namespace gen
