// The build gives Learner::forecast a templated question type so only
// the attention input can vary. All other decisions use the base class.
#include "project.h"

namespace direct {
struct Views : Question {
    Question now;
    const string &mode;
    Views(Memory &live, Memory &fresh, const Text &text, const string &read)
        : Question(live, text, "answer"), now(fresh, text, "reset"), mode(read) {}

    Pins focus(Word i) const {
        Pins f = Question::focus(i);
        if (mode == "original") return f;
        // Keys are ordered by field in Question::focus. Only the four
        // conditional keys can change; their existing partners stay live.
        if (mode != "lexical") {
            const Pins alone = now.focus(i);
            f[1] = alone[1];
            f[13] = alone[13];
            f[15] = (mode == "split" || mode == "fresh-q")
                  ? alone[15] : pin(16, 0, width(mem.m.questions[i]));
            if (mode == "split" || mode == "fresh-lex") {
                f[17] = alone[17];
                return f;
            }
        }
        f[17] = pin(18, 0, same32(i, old));
        return f;
    }
};

void read(Learner &reader, const string &name, const string &mode) {
    ifstream in("questions.tape", ios::binary);
    ofstream out(name+"-"+mode+".bin", ios::binary);
    assert(in && out);
    Word remaining = get<Word>(in);
    while (in.peek() != EOF) {
        auto base = reader.lex.words.size();
        auto story = read_text(in);
        Memory live(reader.lex, story), fresh(reader.lex, story);
        while (get<Word>(in)) {
            Views q(live, fresh, read_text(in), mode);
            auto r = reader.forecast(q, "answer");
            r.commit(out, reader.lex);
            if (r.cycle == absent) live.m.vote(reader.lex.decode(r.answer), live.m.replies);
            live.prior = r.selected;
            live.turn = increment(live.turn);
            remaining = sub(remaining, 1);
        }
        reader.lex.clear_private(base);
    }
    assert(!remaining && out);
}
} // namespace direct

int main(int argc, char **argv) {
    if (argc < 3) throw std::runtime_error("views PREFIX MODES...");
    std::string stem = argv[1];
    direct::Learner src, compact;
    src.load(stem+".model");
    assert(src.history.answers.size() == 1 && src.source.cells.empty());
    assert(src.order.cells.empty() && src.stop.cells.empty());
    direct::project(src.focus, compact.focus, true, "compact");
    direct::project(src.start, compact.start, false, "compact");
    compact.save(stem+"-compact.model");
    for (int i = 2; i < argc; ++i) {
        direct::Learner reader;
        reader.load(stem+"-compact.model");
        direct::read(reader, stem, argv[i]);
    }
}
