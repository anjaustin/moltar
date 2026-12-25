// Readout interventions on copies of a single, already trained checkpoint.
// learner.h is the corrected reader up to its command-line entry point.
#include "learner.h"

namespace direct {
bool names_word(bool attention, unsigned field) {
    // Address layouts: Question::focus and Positions::word in features.h.
    if (attention) {
        assert(field >= 1 && field <= 26);
        return field == 4 || (19 <= field && field <= 22) || field >= 25;
    }
    assert(field >= 1 && field <= 34);
    return field <= 3 || (12 <= field && field <= 25) || field == 29 || field >= 33;
}

void project(const VotesBank &src, VotesBank &dst, bool attention, const string &mode) {
    for (const auto &[key, cell] : src.cells) {
        bool literal = names_word(attention, unsigned(key >> 56));
        bool keep = mode == (attention ? "attention" : "opening") ||
                    (mode == "word" && literal) ||
                    ((mode == "shared" || mode == "compact") && !literal);
        // load() puts inference weights in live; save() serializes total.
        if (keep && cell.live) dst.cells.emplace(key, Cell{cell.live, cell.live});
    }
}
} // namespace direct

int main(int argc, char **argv) {
    if (argc != 2) throw std::runtime_error("project SINGLE_TURN_MODEL");
    direct::Learner src;
    src.load(argv[1]);
    assert(src.history.answers.size() == 1 && src.history.winners.empty());
    assert(src.source.cells.empty() && src.order.cells.empty() && src.stop.cells.empty());
    for (const std::string mode : {"neither", "attention", "opening", "word", "shared", "compact"}) {
        direct::Learner dst;
        if (mode != "compact") {
            dst.lex = src.lex;
            dst.pooled = src.pooled;
        }
        direct::project(src.focus, dst.focus, true, mode);
        direct::project(src.start, dst.start, false, mode);
        dst.save(mode+".model");
    }
}
