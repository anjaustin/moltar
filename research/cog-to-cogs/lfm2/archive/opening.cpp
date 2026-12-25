// Diagnostic readout of a later learned decision under each source.
// Prior state always advances with the unchanged corrected reader.
#define main old_entry
#include "aligned.cpp"
#undef main

int main(int argc, char **argv) {
    using namespace direct;
    assert(argc==5);
    Learner learner;
    learner.load(argv[1]);
    ifstream f(argv[2],ios::binary);
    ofstream out(argv[3],ios::binary), trace(argv[4]);
    Word turns=get<Word>(f);
    while (f.peek()!=EOF) {
        size_t first=learner.lex.words.size();
        Memory mem(learner.lex,read_text(f));
        while(get<Word>(f)) {
            Question q(mem,read_text(f),"full");
            auto r=learner.forecast(q,"full");
            r.commit(out,learner.lex);
            Word top=absent,record=absent;
            Key best=0;
            for(Word i=0; i<mem.lines.size(); ++i) {
                Positions positions(q,i);
                Word j=learner.start.choose(positions.size(),[&](Word a){return positions.word(a);});
                Key v=learner.start.score(positions.word(j));
                if(top==absent || better(v,best)) {
                    top=j;
                    best=v;
                    record=i;
                }
                if(i==r.selected && !r.recalled) assert(j==r.indices[0]);
            }
            trace<<r.selected<<" "<<record<<" "<<top<<"\n";
            if(r.cycle==absent)mem.m.vote(learner.lex.decode(r.answer),mem.m.replies);
            mem.prior=r.selected;
            mem.turn=increment(mem.turn);
            --turns;
        }
        learner.lex.clear_private(first);
    }
    assert(!turns && !f.bad() && out && trace);
}
