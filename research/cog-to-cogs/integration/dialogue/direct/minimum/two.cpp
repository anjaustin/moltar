// Reproduce the first two answer-only lessons of each story in isolation.
#include "learner.h"

namespace direct {
void run(const string &input, const string &out) {
    ifstream in(input, ios::binary);
    ofstream before(out+"/before.bin", ios::binary), after(out+"/after.bin", ios::binary),
             credit(out+"/feedback.bin", ios::binary);
    Word total = get<Word>(in), count = 0, stories = 0;
    while (in.peek() != EOF) {
        Text story = read_text(in);
        Learner reader;
        Memory mem(reader.lex, story);
        vector<Text> questions;
        while (get<Word>(in)) {
            ++count;
            auto query = read_text(in);
            if (questions.size() == 2) { read_text(in); continue; }
            questions.push_back(query);
            Question q(mem, query, "answer");
            auto r = reader.forecast(q, "answer");
            r.commit(before, reader.lex);
            auto text = read_text(in);
            auto answer = reader.lex.encode(text);
            Target target(mem, answer, absent, absent, absent, false);
            reader.teach(q, target, answer, Word(3-questions.size()), credit);
            mem.m.vote(text, mem.m.replies);
            mem.prior = r.selected;
            mem.turn = increment(mem.turn);
        }
        if (questions.size() != 2) continue;
        ++stories;
        for (auto *bank : reader.banks())
            for (auto &entry : bank->cells) entry.second.live = entry.second.total;
        Memory fresh(reader.lex, story);
        for (const auto &text : questions) {
            Question q(fresh, text, "answer");
            auto r = reader.forecast(q, "answer");
            r.commit(after, reader.lex);
            if (r.cycle == absent) fresh.m.vote(reader.lex.decode(r.answer), fresh.m.replies);
            fresh.prior = r.selected;
            fresh.turn = increment(fresh.turn);
        }
    }
    assert(total == count && before && after && credit);
    cout << stories << " independent two-turn trials" << endl;
}
}

int main(int argc, char **argv) {
    if (argc != 3) throw std::runtime_error("ANSWER_TAPE OUTPUT_DIRECTORY");
    direct::run(argv[1], argv[2]);
}
