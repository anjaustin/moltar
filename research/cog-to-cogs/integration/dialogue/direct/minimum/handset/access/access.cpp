// Read-only interventions after a single, isolated pointer lesson.
// project.h contains the archived compact projection and original Learner.
#include "project.h"

namespace direct {
Key address_for(Key k, unsigned mask) {
    constexpr Key low = (Key{1} << 28)-1;
    Word field = Word(k >> 56), x = Word((k >> 28) & low), y = Word(k & low);
    if (field == 2 && (mask & 1)) {
        assert(!y);
        return pin(1, x);
    }
    if ((field == 14 && (mask & 2)) || (field == 16 && (mask & 4)) ||
        (field == 18 && (mask & 8))) {
        assert(!x);
        return pin(field == 14 ? 6 : field == 16 ? 11 : 10, y);
    }
    if (field == 24 && (mask & 16)) {
        // distance_key(0,i) = 1 + width(i), including i == 0.
        assert(x && x <= 33 && !y);
        return pin(1, sub(x, 1));
    }
    return k;
}

void combine(const Learner &src, const string &path, unsigned mask, bool compact) {
    Learner dst;
    assert(src.history.answers.size() == 1 && src.history.winners.empty());
    assert(src.source.cells.empty() && src.order.cells.empty() && src.stop.cells.empty());
    assert(src.pooled.size() == 1 && src.pooled[0][0] == 1 && !src.pooled[0][1]);
    if (compact) {
        project(src.start, dst.start, false, "compact");
    } else {
        dst.lex = src.lex;
        dst.pooled = src.pooled;
        for (const auto &[k, v] : src.start.cells) dst.start.cells[k].total = v.live;
    }
    for (const auto &[k, v] : src.focus.cells) {
        if (!v.live || (compact && names_word(true, unsigned(k >> 56)))) continue;
        auto &to = dst.focus.cells[address_for(k, mask)].total;
        to = sum(to, v.live);
    }
    dst.save(path);
}

// Ordinary, question-only and reset passes use the untouched reader binary.
// Here we also need private replies without earlier questions, and a second
// readout at each original state with only the baseline reply written back.
void control(istream &in, const string &name, const string &mode, const string &model,
             const string &original) {
    Learner reader, base;
    reader.load(model);
    bool fixed = mode == "fixed";
    ofstream out(name+".bin", ios::binary), advances;
    if (fixed) {
        base.load(original);
        assert(base.lex.words == reader.lex.words);
        advances.open(name+"-base.bin", ios::binary);
    } else assert(mode == "current" || mode == "private");
    Word expected = get<Word>(in), n = 0;
    while (in.peek() != EOF) {
        size_t start = reader.lex.words.size();
        Memory mem(reader.lex, read_text(in));
        while (get<Word>(in)) {
            if (!fixed) fill(mem.m.questions.begin(), mem.m.questions.end(), 0);
            if (mode == "current") fill(mem.m.replies.begin(), mem.m.replies.end(), 0);
            Question q(mem, read_text(in), "answer");
            Reply r = reader.forecast(q, "answer");
            r.commit(out, reader.lex);
            if (fixed) {
                // Share one vocabulary, question, and memory. Only the
                // attention bank differs between the two compact readouts.
                swap(reader.focus, base.focus);
                r = reader.forecast(q, "answer");
                swap(reader.focus, base.focus);
                r.commit(advances, reader.lex);
            }
            if (r.cycle == absent) mem.m.vote(reader.lex.decode(r.answer), mem.m.replies);
            mem.prior = r.selected;
            mem.turn = increment(mem.turn);
            ++n;
        }
        reader.lex.clear_private(start);
    }
    assert(n == expected && out && (!fixed || advances));
    cout << name << ": " << n << " committed" << endl;
}
} // namespace direct

int main(int argc, char **argv) {
    if (argc >= 5 && (std::string(argv[1]) == "compact" || std::string(argv[1]) == "raw")) {
        direct::Learner model;
        model.load(argv[2]);
        for (int i = 4; i < argc; ++i) {
            unsigned mask = std::stoul(argv[i]);
            assert(mask < 32);
            direct::combine(model, std::string(argv[3])+"-"+argv[i]+".model", mask,
                            std::string(argv[1]) == "compact");
        }
    } else if (argc == 7 && std::string(argv[1]) == "free") {
        std::ifstream in(argv[2], std::ios::binary);
        assert(in);
        direct::control(in, argv[3], argv[4], argv[5], argv[6]);
    } else throw std::runtime_error("compact|raw MODEL PREFIX MASK... | free TAPE PREFIX MODE MODEL BASE");
}
