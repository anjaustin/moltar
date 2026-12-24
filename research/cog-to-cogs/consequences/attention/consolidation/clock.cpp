// The selector, role addresses, working memory, and voting rules are
// compiled directly from the earlier checkpoint's unmodified source.
#include "selector.h"

int main(int argc,char **argv) {
    using namespace attention;
    if (argc!=4) throw runtime_error("tape attention-run output");
    string prior=argv[2],out=argv[3];
    ifstream in(argv[1],ios::binary),previous(prior+"/choices.bin",ios::binary);
    ofstream log(out+"/selected.bin",ios::binary);
    if (!in || !previous) throw runtime_error("missing training source");
    Selector selector;
    Bank bank(0);
    Clocked clock(bank,selector);
    vector<Word> truth{absent};
    Tape tape{reset_pair},row{reset_pair};
    Word begin=1;
    uint64_t silent=0,offered=0,novel=0,accepted=0,gains=0,losses=0;
    while (in.peek()!=EOF) {
        auto prior_decision=get<Decision>(previous);
        Word incumbent=prior_decision.after_gap;
        Episode episode;
        episode.retrieve(row,row.size());
        assert(episode.value==prior_decision.episode && episode.length==prior_decision.length);
        selector.latched.clear();
        Word decision=incumbent;
        if (episode.length && !same(incumbent,episode.value)) {
            ++offered;
            auto probe=bank.links.find(address(0,row.back()[0]));
            if (probe==bank.links.end()) ++silent;
            else {
                Word base=absent;
                bank.predict(row,base);
                clock.context.assign(1,probe->second);
                for (auto c:bank.pending) clock.context.push_back(c.id);
                decision=clock.contest(row,row.size(),binding,binding,incumbent,episode.value,
                                       Word(clock.context.size()),episode.length);
                if (!clock.count(probe->second,episode.value)) {
                    ++novel;
                    accepted+=decision==episode.value;
                }
            }
        }
        put(log,decision);
        Word y=get<Word>(in);
        selector.teach(y);
        gains+=decision==y && incumbent!=y;
        losses+=decision!=y && incumbent==y;
        tape.push_back(row.back());
        truth.push_back(y);
        if (y) row.push_back({y,absent});
        else {
            // No support writes from this row were visible during its disputes.
            for (Word t=begin;t<truth.size();++t) {
                bank.previous.push_back(0);
                bank.observe(tape,truth,t,0,1);
            }
            begin=Word(truth.size());
            row.resize(1);
        }
    }
    assert(begin==truth.size() && previous.peek()==EOF);
    const size_t learned=selector.cells.size();
    // No other pathway can consult or update these credit addresses.
    Selector earlier;
    earlier.load(prior);
    for (auto [key,v]:earlier.cells) if (((key>>32)&7)!=binding) selector.cells.emplace(key,v);
    selector.save(out);
    rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage)) throw runtime_error("getrusage");
    ofstream stats(out+"/training.json");
    stats << "{\"events\":" << truth.size()-1 << ",\"offered\":" << offered
          << ",\"missing_probe\":" << silent << ",\"trials\":" << selector.trials
          << ",\"decisive\":" << selector.decisive << ",\"binding_addresses\":" << learned
          << ",\"new_transition\":" << novel << ",\"new_accepted\":" << accepted
          << ",\"gains\":" << gains << ",\"losses\":" << losses
          << ",\"written\":" << selector.cells.size() << ",\"peak_rss\":" << usage.ru_maxrss << "}\n";
}
