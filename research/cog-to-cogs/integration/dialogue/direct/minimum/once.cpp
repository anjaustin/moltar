// The driver supplies only the story and current question before commitment.
// Every trial instantiates a new, empty copy of the verified learner.
#include "learner.h"

namespace direct {
template<class F>
void check_margin(ostream &out, VotesBank &bank, Word n, Word target, F features) {
    // The initial scores are all zero. Candidate zero wins the tie.
    const auto positive = features(target), negative = features(0);
    map<Key, int64_t> difference;
    for (Key k : positive) ++difference[k];
    for (Key k : negative) --difference[k];
    Key squared = 0;
    for (auto [k, count] : difference) {
        squared += Key(count*count);
        auto cell = bank.cells.find(k);
        assert(Key(count) == (cell == bank.cells.end() ? 0 : cell->second.live));
    }
    Key a = bank.score(positive), b = bank.score(negative);
    assert(a-b == squared && better(a, b) == (squared > 0));
    put(out, target);
    put(out, bank.choose(n, features));
    put(out, squared);
}

void trial(const Text &story, istream &input, ostream &before, ostream &after,
           ostream &credit, ostream &ranks) {
    Learner reader;
    Memory mem(reader.lex, story);
    Question q(mem, read_text(input), "answer");
    Reply first = reader.forecast(q, "answer");
    assert(first.selected == 0 && first.indices == Units{0} && first.cycle == absent);
    first.commit(before, reader.lex);
    auto answer = reader.lex.encode(read_text(input));
    Target target(mem, answer, absent, absent, absent, false);
    reader.teach(q, target, answer, 1, credit);
    for (auto *bank : reader.banks())
        for (const auto &entry : bank->cells)
            assert(entry.second.live == entry.second.total);
    // No history advance or answer evidence between these two forecasts.
    auto next = reader.forecast(q, "answer");
    next.commit(after, reader.lex);
    if (target.steps.empty()) {
        assert(next.recalled && next.answer == answer);
    } else {
        assert(!next.recalled);
        check_margin(ranks, reader.focus, Word(mem.lines.size()), target.sentence,
                     [&](Word i) { return q.focus(i); });
        Positions pos(q, target.sentence);
        check_margin(ranks, reader.start, pos.size(), target.steps.front(),
                     [&](Word i) { return pos.word(i); });
    }
}

void run(const string &path, const string &out) {
    ifstream in(path, ios::binary);
    ofstream before(out+"/before.bin", ios::binary), after(out+"/after.bin", ios::binary),
             credit(out+"/feedback.bin", ios::binary), ranks(out+"/choices.bin", ios::binary);
    Word expected = get<Word>(in), n = 0;
    while (in.peek() != EOF) {
        const Text story = read_text(in);
        while (get<Word>(in)) {
            trial(story, in, before, after, credit, ranks);
            ++n;
        }
    }
    assert(n == expected && before && after && credit && ranks);
    cout << n << " independent one-turn trials" << endl;
}
}

int main(int argc, char **argv) {
    if (argc != 3) throw std::runtime_error("ANSWER_TAPE OUTPUT_DIRECTORY");
    direct::run(argv[1], argv[2]);
}
