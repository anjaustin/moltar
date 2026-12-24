// Sparse execution of the netlists in switches.py. One clock presents a symbol
// only after the forecasts and all competing inputs have been latched.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unordered_map>
#include <vector>

using Word = uint32_t;
using Address = uint64_t;
constexpr Word absent = UINT32_MAX, reset_prior = absent-1;
#include "switches.h"

using namespace std;
using Clock = chrono::steady_clock;
using Pair = array<Word, 2>;
using Tape = vector<Pair>;
constexpr Pair reset_pair = {0, reset_prior};

Address address(Word a, Word b) { return (Address(a) << 32) | b; }
struct Index {
    size_t operator()(Address a) const {
        // Both halves affect the low bucket bits. Keys are always compared in full.
        return (a >> 32) * 2654435761u + Word(a) * 65537ull;
    }
};
using RAM = unordered_map<Address, Word, Index>;

template<class T> void put(ostream &out, const T &x) {
    out.write(reinterpret_cast<const char *>(&x), sizeof x);
    if (!out) throw runtime_error("short write");
}
template<class T> T get(istream &in) {
    T x;
    in.read(reinterpret_cast<char *>(&x), sizeof x);
    if (!in) throw runtime_error("short read");
    return x;
}
template<class T> void dump(ostream &out, const vector<T> &v) {
    put(out, uint64_t(v.size()));
    out.write(reinterpret_cast<const char *>(v.data()), sizeof(T)*v.size());
    if (!out) throw runtime_error("short vector write");
}
template<class T> void restore(istream &in, vector<T> &v) {
    v.resize(get<uint64_t>(in));
    in.read(reinterpret_cast<char *>(v.data()), sizeof(T)*v.size());
    if (!in) throw runtime_error("short vector read");
}

struct Contest {
    Word id, left, right;
};

struct Reports {
    uint64_t compared=0, different=0, both_wrong=0, challenges=0, left_won=0,
             changed=0, deferred=0, closed=0, opened=0, undo=0;

    Word teach(Word state, const Contest &c, Word y, bool enabled) {
        Word result = credit(c.left, c.right, y);
        bool distinct = c.left != absent && c.right != absent && c.left != c.right;
        // Counters and assertions only observe the transaction.
        ++compared;
        different += distinct;
        both_wrong += distinct && !result;
        assert(result == (!distinct ? 0u : c.left == y ? 1u : c.right == y ? 2u : 0u));
        if (!result) return state;
        const Board &b = board[state];
        const Action &a = b.update[enabled][result & 1];
        const Board &after = board[a.state];
        ++challenges;
        left_won += result & 1;
        changed += after.left != b.left;
        deferred += after.left != (result & 1);
        closed += a.launch && !after.open;
        opened += a.launch && after.open;
        undo += a.undo;
        return a.state;
    }

    void print(ostream &out) const {
        out << "\"compared\":" << compared << ",\"different\":" << different
            << ",\"both_wrong\":" << both_wrong << ",\"challenges\":" << challenges
            << ",\"left_won\":" << left_won << ",\"changed\":" << changed
            << ",\"deferred\":" << deferred << ",\"protected\":" << closed
            << ",\"opened\":" << opened << ",\"undo\":" << undo;
    }
};

struct Cell {
    Word parent, input, best=absent, peak=0, first=0, gate=0, split=0, head=0;
};
struct Edge {
    Word cell, target, count, first;
};
static_assert(sizeof(Cell) == 32 && sizeof(Edge) == 16);

struct Bank {
    Word side, depth=0;
    RAM links, counters;
    vector<Cell> cells{{0,0}};
    vector<Edge> edges{{0,0,0,0}};
    vector<Word> previous{0}; // Prior occurrence at the same unsplit leaf.
    vector<Contest> pending;
    uint64_t redistributed=0, divisions=0;
    Reports reports;

    explicit Bank(Word side):side(side) {}

    Word predict(const Tape &tape, Word &base) {
        pending.clear();
        Word id=0, answer=absent;
        base=absent;
        for (auto it=tape.rbegin(); it!=tape.rend(); ++it) {
            auto link = links.find(address(id, (*it)[side]));
            if (link == links.end()) break;
            id = link->second;
            const Cell &c = cells[id];
            assert(c.best != absent && board[c.gate].left < 2);
            if (c.parent) {
                pending.push_back({id, answer, c.best});
                answer = choose(answer, c.best, board[c.gate].left);
            } else {
                base = answer = c.best;
            }
            if (!c.split) break;
        }
        return answer;
    }

    void count(Word id, Word y, Word time) {
        auto [k, fresh] = counters.try_emplace(address(id,y), Word(edges.size()));
        if (fresh) edges.push_back({id,y,0,time});
        Edge &e = edges[k->second];
        Cell &c = cells[id];
        assert(e.count < absent);
        e.count = increment(e.count);
        Word take = promote(e.count, c.peak, e.first, c.first);
        assert(take == (e.count > c.peak || (e.count == c.peak && e.first < c.first)));
        if (take) {
            c.best = y;
            c.peak = e.count;
            c.first = e.first;
        }
    }

    // The first incompatible consequence opens one more address line.
    // Until then a leaf holds an occurrence chain. Afterward the children
    // own those records. Replay routes evidence only; it cannot train a gate.
    void observe(const Tape &tape, const vector<Word> &truth, Word time, Word parent, Word level) {
        assert(level <= time);
        Word x = tape[time-level+1][side], y = truth[time];
        auto [k, fresh] = links.try_emplace(address(parent,x), Word(cells.size()));
        if (fresh) cells.push_back({parent,x});
        Word id = k->second;
        depth = max(depth,level);
        if (divide(cells[id].best, y, x != reset_pair[side], cells[id].split)) {
            ++divisions;
            cells[id].split = 1;
            vector<Word> earlier;
            for (Word i=cells[id].head; i; i=previous[i]) earlier.push_back(i);
            cells[id].head = 0;
            assert(!earlier.empty());
            for (auto j=earlier.rbegin(); j!=earlier.rend(); ++j) {
                assert(*j < time && truth[*j] == cells[id].best);
                ++redistributed;
                observe(tape, truth, *j, id, level+1);
            }
        }
        count(id,y,time);
        if (cells[id].split) {
            observe(tape,truth,time,id,level+1);
        } else {
            previous[time] = cells[id].head;
            cells[id].head = time;
        }
    }

    void teach(const Tape &tape, const vector<Word> &truth, bool enabled) {
        for (const auto &c: pending) {
            Word &s = cells[c.id].gate;
            s = reports.teach(s,c,truth.back(),enabled);
        }
        assert(previous.size() == tape.size()-1);
        previous.push_back(0);
        observe(tape,truth,Word(tape.size()-1),0,1);
    }

    void save(ostream &out, const string &path) const {
        put(out,depth);
        dump(out,cells);
        ofstream support(path,ios::binary);
        dump(support,edges);
        dump(support,previous);
    }

    void load(istream &in) {
        depth = get<Word>(in);
        restore(in,cells);
        links.reserve(cells.size());
        for (Word i=1; i<cells.size(); ++i) {
            auto &c = cells[i];
            assert(c.parent < i && c.gate < 512 && board[c.gate].left < 2);
            links.emplace(address(c.parent,c.input),i);
        }
        assert(links.size()+1 == cells.size());
    }

    void print(ostream &out) const {
        uint64_t right=0, locked=0;
        for (const Cell &c: cells) {
            right += !board[c.gate].left;
            locked += !board[c.gate].open;
        }
        out << "{\"addresses\":" << cells.size()-1 << ",\"edges\":" << edges.size()-1
            << ",\"depth\":" << depth << ",\"divisions\":" << divisions
            << ",\"redistributed\":" << redistributed << ",\"favor_specialist\":" << right
            << ",\"locked\":" << locked << ",";
        reports.print(out);
        out << "}";
    }
};

// Order of fields on the prediction tape. No target is an input.
struct Forecast {
    Word frequency, observed, prior_base, prior, answer, gate;
};
static_assert(sizeof(Forecast)==24);

struct Fabric {
    Bank observed{0}, prior{1};
    RAM bridge;
    Reports reports;

    Forecast predict(const Tape &tape) {
        Forecast f{};
        f.observed = observed.predict(tape,f.frequency);
        f.prior = prior.predict(tape,f.prior_base);
        auto it = bridge.find(address(tape.back()[0],tape.back()[1]));
        f.gate = (it==bridge.end() ? 0 : it->second);
        f.answer = choose(f.observed,f.prior,board[f.gate].left);
        return f;
    }

    void teach(const Tape &tape, const vector<Word> &truth, const Forecast &f, bool enable) {
        Word after = reports.teach(f.gate,{0,f.observed,f.prior},truth.back(),enable);
        if (after != f.gate) bridge[address(tape.back()[0],tape.back()[1])] = after;
        observed.teach(tape,truth,enable);
        prior.teach(tape,truth,enable);
    }

    void save(const string &path) const {
        ofstream out(path+"/model.bin",ios::binary);
        observed.save(out,path+"/observed.bin");
        prior.save(out,path+"/prior.bin");
        vector<array<Word,3>> sorted;
        for (auto [k,v]: bridge) sorted.push_back({Word(k>>32),Word(k),v});
        sort(sorted.begin(),sorted.end());
        dump(out,sorted);
    }

    void load(const string &path) {
        ifstream in(path+"/model.bin",ios::binary);
        observed.load(in);
        prior.load(in);
        vector<array<Word,3>> sorted;
        restore(in,sorted);
        for (auto [a,b,v]: sorted) {
            assert(v<512 && board[v].left<2);
            bridge.emplace(address(a,b),v);
        }
        assert(bridge.size()==sorted.size() && in.peek()==EOF);
    }
};

void train(istream &in, const string &path, bool enable) {
    Fabric model;
    Tape tape{reset_pair};  // Index zero is the null pointer.
    vector<Word> truth{absent};
    ofstream log(path+"/commitments.bin",ios::binary);
    Word rows=0, hits=0, missing=0;
    auto start=Clock::now();
    while (in.peek()!=EOF) {
        tape.push_back(reset_pair);
        ++rows;
        for (;;) {
            Forecast f=model.predict(tape);
            put(log,f);
            Word y=get<Word>(in);
            assert(y<reset_prior && tape.size()<reset_prior);
            truth.push_back(y);
            assert(truth.size()==tape.size());
            hits += y==f.answer;
            missing += f.answer==absent;
            model.teach(tape,truth,f,enable);
            if (!y) break;
            tape.push_back({y,f.answer});
        }
        if (rows%5000==0) cout << "feedback=" << enable << " rows=" << rows
                               << " events=" << tape.size()-1 << endl;
    }
    auto end=Clock::now();
    log.close();
    model.save(path);
    uint64_t locked=0, favor_prior=0;
    for (auto [key,v]: model.bridge) {
        locked += !board[v].open;
        favor_prior += !board[v].left;
    }
    rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage)!=0) throw runtime_error("cannot read memory usage");
    ofstream out(path+"/stats.json");
    out << "{\"feedback\":" << enable << ",\"rows\":" << rows << ",\"events\":" << tape.size()-1
        << ",\"online_hits\":" << hits << ",\"online_missing\":" << missing
        << ",\"peak_rss\":" << usage.ru_maxrss
        << ",\"stream_ns\":" << chrono::duration_cast<chrono::nanoseconds>(end-start).count()
        << ",\"observed\":";
    model.observed.print(out);
    out << ",\"prior\":";
    model.prior.print(out);
    out << ",\"bridge\":{\"written\":" << model.bridge.size() << ",\"locked\":" << locked
        << ",\"favor_prior\":" << favor_prior << ",";
    model.reports.print(out);
    out << "}}\n";
}

void infer(istream &in, const string &path, const string &output, bool free_run) {
    Fabric model;
    model.load(path);
    ofstream out(output,ios::binary);
    const size_t depth=max(model.observed.depth,model.prior.depth);
    while (in.peek()!=EOF) {
        Tape tape{reset_pair};
        for (;;) {
            Forecast f=model.predict(tape);
            if (!free_run) put(out,f);
            Word y=get<Word>(in);
            if (!y) break;
            tape.push_back({y,f.answer});
        }
        if (!free_run) continue;
        // The generated suffix is separate from the prompt. Only the read
        // history advances. No teacher, support bank or write port is present.
        vector<Word> emitted;
        map<Tape,uint64_t> visited;
        uint64_t entry=0;
        Word status;
        for (;;) {
            // Both banks can read at most 'depth' pairs. Including any older
            // pair cannot affect any future lookup on the frozen checkpoint.
            Tape state(tape.end()-min(depth,tape.size()),tape.end());
            auto [it,fresh]=visited.emplace(std::move(state),emitted.size());
            if (!fresh) { status=2; entry=it->second; break; }
            Forecast f=model.predict(tape);
            if (!f.answer || f.answer==absent) { status=(f.answer==absent); break; }
            emitted.push_back(f.answer);
            tape.push_back({f.answer,f.answer});
        }
        put(out,status);
        put(out,entry);
        dump(out,emitted);
    }
}

int main(int argc, char **argv) {
    if (argc!=5) throw runtime_error("expected mode, tape, checkpoint, feedback enable or output");
    string mode=argv[1];
    ifstream in(argv[2],ios::binary);
    if (!in) throw runtime_error("cannot open tape");
    if (mode=="train") train(in,argv[3],stoi(argv[4])!=0);
    else if (mode=="forced" || mode=="free") infer(in,argv[3],argv[4],mode=="free");
    else throw runtime_error("invalid mode");
}
