#include "features.h"

namespace direct {
struct Reply {
    Word selected = absent, recalled = 0, cycle = absent;
    Units indices, answer;
    void commit(ostream &out, const Lexicon &lex) const {
        put(out, selected); put(out, recalled); put(out, cycle);
        dump(out, indices);
        put(out, Word(answer.size()));
        for (Word w : answer) dump(out, lex.words.at(w));
    }
};

struct Target {
    Word sentence = absent, exact = 0;
    Units steps;
    Target(const Memory &mem, const Units &answer, Word annotated, Word begin, Word end, bool spans) {
        assert(!answer.empty());
        // The annotation is only on the teacher side of the clock.
        if (spans && annotated != absent) sentence = mem.sentence.at(annotated);
        Word chosen = absent, any = absent;
        for (Word j = 0; j+answer.size() <= mem.story.size(); ++j) {
            if (!equal(answer.begin(), answer.end(), mem.story.begin()+j)) continue;
            bool inside = spans && j >= begin && j+answer.size() <= end;
            if (inside) exact = increment(exact);
            if (mem.sentence[j] != mem.sentence[j+answer.size()-1]) continue;
            if (!spans && sentence == absent) sentence = mem.sentence[j];
            if (sentence != mem.sentence[j]) continue;
            if (any == absent) any = j;
            if (inside && chosen == absent) chosen = j;
        }
        if (sentence == absent) return;
        if (chosen == absent) chosen = any;
        if (chosen != absent) {
            Word start = sub(chosen, mem.offset[sentence]);
            for (Word k = 0; k < answer.size(); ++k) steps.push_back(add32(start,k));
            return;
        }
        // An ordered answer can also jump between nonadjacent words.
        // Prefer the next occurrence after the last pointer, then the first.
        const auto &line = mem.lines[sentence];
        for (Word y : answer) {
            auto it = find(line.begin()+(steps.empty() ? 0 : steps.back()+1), line.end(), y);
            if (it == line.end()) it = find(line.begin(), line.end(), y);
            if (it == line.end()) { steps.clear(); return; }
            steps.push_back(Word(it-line.begin()));
        }
    }
};

struct Learner {
    Lexicon lex;
    Recall history;
    VotesBank focus, source, start, order, stop;
    vector<Pair> pooled;
    array<VotesBank *, 5> banks() { return {&focus, &source, &start, &order, &stop}; }

    Reply forecast(const Question &q, const string &arm) {
        Reply r;
        auto attend = [&](Word i) { return q.focus(i); };
        r.selected = arm == "lexical" ? q.old : focus.choose(Word(q.mem.lines.size()), attend);
        Word a = history.read(q.q);
        if (r.selected == absent || (arm != "point" && a && better(source.score(q.route(r.selected)), 0))) {
            r.recalled = 1;
            r.answer = history.answers.at(a);
            return r;
        }
        Positions pos(q, r.selected);
        Word first = arm == "first" ? 0 : start.choose(pos.size(), [&](Word j) { return pos.word(j); });
        Word last = first;
        // After the opening, the decision state is (immutable input,
        // first, last). Pooled stopping additionally depends on length.
        Units seen(pos.size(), absent);
        for (;;) {
            bool opening = r.indices.empty();
            if (!opening && arm != "pooled") {
                if (seen[last] != absent) {
                    r.cycle = seen[last];
                    return r;
                }
                seen[last] = Word(r.indices.size());
            }
            r.indices.push_back(last);
            r.answer.push_back(pos.line.at(last));
            bool more;
            if (arm == "pooled") {
                auto counts = pooled.at(r.indices.size()-1);
                more = above(counts[1], counts[0]);
            } else more = better(stop.score(pos.more(first,last,opening)), 0);
            if (!more) return r;
            if (arm == "adjacent") last = last+1 == pos.size() ? 0 : increment(last);
            else last = order.choose(pos.size(), [&](Word j) { return pos.order(last,j); });
        }
    }

    void teach(const Question &q, const Target &t, const Units &answer, Word remaining, ostream &log) {
        if (t.sentence != absent)
            focus.choose(Word(q.mem.lines.size()), [&](Word i) { return q.focus(i); }, t.sentence);
        // Without a usable line, learn recall from the actual forecast line.
        Word i = t.sentence;
        if (i == absent)
            i = focus.choose(Word(q.mem.lines.size()), [&](Word j) { return q.focus(j); });
        source.binary(q.route(i), t.steps.empty());
        if (!t.steps.empty()) {
            Positions p(q, i);
            start.choose(p.size(), [&](Word j) { return p.word(j); }, t.steps.front());
            assert(t.steps.size() == answer.size());
            for (Word k = 0; k < t.steps.size(); ++k) {
                Word cur = t.steps[k];
                assert(p.line[cur] == answer[k]);
                bool more = k+1 < t.steps.size();
                stop.binary(p.more(t.steps[0], cur, !k), more);
                if (more) order.choose(p.size(), [&](Word j) { return p.order(cur,j); }, t.steps[k+1]);
            }
        }
        put(log, t.sentence); put(log, t.exact); dump(log, t.steps);
        for (auto *bank : banks()) {
            put(log, Word(bank->pending.size()));
            bank->close(remaining);
        }
        if (t.steps.empty()) history.learn(q.q, answer);
        else {
            if (pooled.size() < answer.size()) pooled.resize(answer.size());
            for (Word k = 0; k < answer.size(); ++k) {
                Word &v = pooled[k][k+1 < answer.size()];
                v = increment(v);
            }
        }
    }

    void save(const string &name) {
        ofstream f(name, ios::binary);
        put(f, Word(lex.words.size()));
        for (Word i = 1; i < lex.words.size(); ++i) dump(f, lex.words[i]);
        history.save(f);
        dump(f, pooled);
        for (auto *b : banks()) b->save(f);
    }
    void load(const string &name) {
        ifstream f(name, ios::binary);
        Word n = get<Word>(f);
        for (Word i = 1; i < n; ++i) {
            Units u;
            restore(f,u);
            Word id = lex.bind(u);
            assert(id == i);
        }
        history.load(f);
        restore(f, pooled);
        for (auto *b : banks()) b->load(f);
        assert(f.peek() == EOF);
    }
    void run(istream &in, const string &name, const string &arm, bool train) {
        ofstream log(name+".bin", ios::binary), feedback;
        if (train) feedback.open(name+".credit", ios::binary);
        Word turns = get<Word>(in), remaining = turns;
        bool spans = arm == "full";
        while (in.peek() != EOF) {
            size_t base = lex.words.size();
            Memory mem(lex, read_text(in));
            while (get<Word>(in)) {
                Question q(mem, read_text(in), arm);
                auto r = forecast(q, arm);
                r.commit(log, lex);
                mem.prior = r.selected;
                mem.turn = increment(mem.turn);
                if (train) {
                    Word at = absent, lo = absent, hi = absent;
                    if (spans) { at = get<Word>(in); lo = get<Word>(in); hi = get<Word>(in); }
                    auto literal_answer = read_text(in);
                    auto a = lex.encode(literal_answer);
                    Target t(mem, a, at, lo, hi, spans);
                    teach(q, t, a, remaining, feedback);
                    mem.m.vote(literal_answer, mem.m.replies);
                } else if (r.cycle == absent) mem.m.vote(lex.decode(r.answer), mem.m.replies);
                remaining = sub(remaining,1);
            }
            if (!train) lex.clear_private(base);
        }
        assert(remaining == 0);
        if (train) save(name+".model");
        cout << name << ": " << turns << " committed" << endl;
    }
};
} // namespace direct

int main(int argc, char **argv) {
    if (argc != 6) throw runtime_error("train|free INPUT NEW_OUTPUT ARM MODEL_OR_DASH");
    string mode = argv[1], arm = argv[4];
    ifstream in(argv[2], ios::binary);
    if (!in) throw runtime_error("missing input");
    direct::Learner model;
    if (mode == "free") model.load(argv[5]);
    else if (mode != "train" || (arm != "full" && arm != "answer")) throw runtime_error("bad mode");
    model.run(in, argv[3], arm, mode == "train");
}
