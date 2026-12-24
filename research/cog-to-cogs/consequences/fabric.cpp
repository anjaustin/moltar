// local.h is the unmodified prefix of plasticity/fabric.cpp through train().
#include "local.h"

namespace delayed {

struct Contact {
    Word source, probe, answer, wins, losses, state, first, witness, visits, support;
};
struct Transition {
    Word from, input, reply;
};
struct Reply {
    Word best=absent, count=0, global=0, first=0;
};
struct Memory {
    vector<Transition> paths{{0,0,0}};
    vector<Reply> replies{{}};
    vector<Pair> support;
    vector<Contact> contacts;
    void save(const string &dir) const {
        ofstream out(dir+"/states.bin",ios::binary);
        dump(out,paths);
        dump(out,replies);
        dump(out,support);
        dump(out,contacts);
    }
    void load(const string &dir) {
        ifstream in(dir+"/states.bin",ios::binary);
        restore(in,paths);
        restore(in,replies);
        restore(in,support);
        restore(in,contacts);
        assert(in.peek()==EOF);
    }
};

// Read all outcomes back through the common continuation. A local cell's
// parent is the history with its earliest symbol removed. Thus following
// parent pointers delivers the wires in forward execution order.
void compile_paths(Memory &m, const string &dir, ostream &stats) {
    ifstream in(dir+"/local/model.bin",ios::binary);
    Word max_depth=get<Word>(in);
    vector<Cell> cells;
    restore(in,cells);
    ifstream evidence(dir+"/local/observed.bin",ios::binary);
    vector<Edge> edges;
    restore(evidence,edges);
    vector<Word> response(cells.size()), root(cells.size());
    RAM links, global;
    Word longest=0;
    for (Word i=1;i<cells.size();++i) {
        const auto &c=cells[i];
        root[i]=c.parent ? root[c.parent] : i;
        // Two outcomes or a repeated observation. Ignore row markers and
        // direct transitions. There must be an intervening event.
        if (!c.input || !cells[c.parent].parent || !(c.split || promote(c.peak,1,0,0))) continue;
        Word path=0, length=0;
        for (Word j=i;j;j=cells[j].parent) {
            Word x=cells[j].input;
            auto [k,fresh]=links.try_emplace(address(path,x),Word(m.paths.size()));
            if (fresh) m.paths.push_back({path,x,0});
            path=k->second;
            ++length;
        }
        assert(length>=3 && length<=max_depth && !m.paths[path].reply);
        longest=max(longest,length);
        m.paths[path].reply=response[i]=Word(m.replies.size());
        m.replies.push_back({});
    }
    for (const Edge &e:edges)
        if (e.cell && !cells[e.cell].parent) global.emplace(address(e.cell,e.target),e.count);
    for (const Edge &e:edges) {
        Word id=response[e.cell];
        if (!id) continue;
        m.support.push_back({id,e.target});
        Reply &r=m.replies[id];
        Word common=global.at(address(root[e.cell],e.target));
        Word wins_tie=promote(common,r.global,e.first,r.first);
        if (promote(e.count,r.count,0,wins_tie))
            r={e.target,e.count,common,e.first};
    }
    stats << "\"forward_states\":" << m.paths.size()-1 << ",\"responses\":" << m.replies.size()-1
          << ",\"response_edges\":" << m.support.size() << ",\"depth\":" << longest;
}

struct Outcome {
    Word y, first, row, count=0, witness=0, wins=0, losses=0, gate=0;
};
struct Source {
    Word lead=0, hits=0, visits=0;
};
struct Lesson {
    Word source, leader;
};
struct Record {
    Word position, known, ready, guess, source;
};

// Pending at the earlier source until a later occurrence of this probe.
// Separate probes have disjoint counters, boards and old forecasts. Execute
// one address at a time in original temporal order to bound resident storage.
void discover(Memory &m, const string &dir, istream &in, ostream &stats) {
    vector<Word> y{0}, start{0};
    vector<Forecast> forecasts{{}};
    vector<vector<Word>> probes(1);
    ifstream prior(dir+"/local/commitments.bin",ios::binary);
    Word begin=1;
    while (in.peek()!=EOF) {
        Word t=Word(y.size()), x=y.back();
        if (x>=probes.size()) probes.resize(x+1);
        probes[x].push_back(t);
        start.push_back(begin);
        forecasts.push_back(get<Forecast>(prior));
        y.push_back(get<Word>(in));
        if (!y.back()) begin=t+1;
    }
    assert(prior.peek()==EOF && !y.back());
    ofstream log(dir+"/reports.bin",ios::binary);
    Reports feedback;
    uint64_t messages=0, hypotheses=0, tested=0, activated=0, wins=0, losses=0;
    vector<Word> seen(probes.size());
    vector<Source> source(probes.size());
    for (Word x=1;x<probes.size();++x) {
        vector<Outcome> outcomes{{absent,0,0}};
        RAM index;
        vector<Lesson> pending;
        vector<Word> touched;
        for (Word t:probes[x]) {
            pending.clear();
            assert(y[t-1]==x);
            Word local=forecasts[t].answer;
            Record before{t,0,0,absent,absent};
            Word best_wins=0, best_losses=0;
            // y[t] is not consulted until this entire fan-in is latched.
            for (Word j=start[t];j+2<t;++j) {
                Word s=y[j];
                if (seen[s]==t) continue;
                seen[s]=t;
                Source &a=source[s];
                pending.push_back({s,a.lead});
                if (!a.lead) continue;
                ++before.known;
                const auto &lead=outcomes[a.lead];
                if (!retain(lead.witness!=0,promote(lead.wins,lead.losses,0,0),
                            promote(lead.count,a.hits,0,0),1-board[lead.gate].left)) continue;
                if (capture(1,1,before.ready!=0,promote(lead.wins,best_wins,lead.losses,best_losses))) {
                    before.guess=lead.y;
                    before.source=s;
                    best_wins=lead.wins;
                    best_losses=lead.losses;
                }
                ++before.ready;
            }
            put(log,before);
            messages+=pending.size();
            tested+=before.known;
            Word target=y[t];
            if (before.ready) {
                ++activated;
                wins+=before.guess==target && local!=target;
                losses+=before.guess!=target && local==target;
            }
            for (auto [s,l]:pending) {
                Source &a=source[s];
                assert(l==a.lead);
                if (!l) touched.push_back(s);
                else {
                    Outcome &o=outcomes[l];
                    Word result=credit(local,o.y,target);
                    if (result==2) o.wins=increment(o.wins);
                    if (result==1) o.losses=increment(o.losses);
                    o.gate=feedback.teach(o.gate,{l,local,o.y},target,true);
                }
                a.visits=increment(a.visits);
                if (same(local,target)) a.hits=increment(a.hits);
                // Even a joint miss allocates or strengthens a response.
                auto [k,fresh]=index.try_emplace(address(s,target),Word(outcomes.size()));
                if (fresh) outcomes.push_back({target,t,start[t]});
                auto &o=outcomes[k->second];
                o.count=increment(o.count);
                if (!o.witness && !same(o.row,start[t])) o.witness=t;
                const auto &other=outcomes[l];
                if (promote(o.count,other.count,o.first,other.first)) a.lead=k->second;
            }
        }
        for (Word s:touched) {
            auto &a=source[s];
            const auto &o=outcomes[a.lead];
            Word enable=retain(o.witness!=0,promote(o.wins,o.losses,0,0),
                               promote(o.count,a.hits,0,0),1-board[o.gate].left);
            if (enable) m.contacts.push_back({s,x,o.y,o.wins,o.losses,o.gate,o.first,o.witness,a.visits,o.count});
            a={};
        }
        hypotheses+=outcomes.size()-1;
        if (x==1 || x%10000==0) cout << "probe " << x << " reports " << messages << endl;
    }
    stats << ",\"events\":" << y.size()-1 << ",\"reports\":" << messages
          << ",\"distinct_responses\":" << hypotheses << ",\"prior_comparisons\":" << tested
          << ",\"retained\":" << m.contacts.size() << ",\"prequential_activations\":" << activated
          << ",\"prequential_gains\":" << wins << ",\"prequential_losses\":" << losses
          << ",\"feedback\":{";
    feedback.print(stats);
    stats << "}";
}

void learn(istream &in,const string &dir) {
    Memory m;
    ofstream stats(dir+"/learning.json");
    stats << "{";
    compile_paths(m,dir,stats);
    discover(m,dir,in,stats);
    m.save(dir);
    rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage)) throw runtime_error("getrusage");
    stats << ",\"peak_rss\":" << usage.ru_maxrss << "}\n";
}

struct Active {
    Word path, length, external;
};
struct Pulse {
    Word contact=0, position=0;
};
struct Decision {
    Forecast local;
    Word gap=absent, source=absent, age=0, contact=0;
    Word path=0, length=0, external=0, suggested=absent, present=0;
    Word answer=absent;
};
static_assert(sizeof(Decision)==16*sizeof(Word));

struct Machine {
    Fabric local;
    Memory memory;
    RAM advance, support;
    vector<vector<Word>> launch;
    explicit Machine(const string &dir) {
        local.load(dir+"/local");
        memory.load(dir);
        for (Word i=1;i<memory.paths.size();++i) {
            auto &p=memory.paths[i];
            assert(p.from<i && p.reply<memory.replies.size());
            advance.emplace(address(p.from,p.input),i);
        }
        for (auto pair:memory.support) support.emplace(address(pair[0],pair[1]),1);
        for (Word i=0;i<memory.contacts.size();++i) {
            Word s=memory.contacts[i].source;
            if (s>=launch.size()) launch.resize(s+1);
            launch[s].push_back(i+1);
        }
    }
};

struct State {
    Machine &m;
    Word mask;
    Tape evidence{reset_pair};
    Tape projected;
    vector<Active> active, next;
    unordered_map<Word,Pulse> waiting;

    State(Machine &model,Word which):m(model),mask(which) {}
    const Tape &current() const { return projected.empty() ? evidence : projected; }

    void step(Word symbol, bool external, Word prediction=absent) {
        if (external) {
            assert(projected.empty());
            evidence.push_back({symbol,prediction});
        } else {
            // Only the private simulation advances. Its unused second slot
            // stays silent. Neither learned bank nor the evidence tape changes.
            if (projected.empty()) projected=evidence;
            projected.push_back({symbol,absent});
        }
        size_t pos=current().size()-1;
        // Mature a launch after one intervening symbol. The source itself
        // must be observed, even when the probe is only being imagined.
        if (pos>=3 && pos-2<evidence.size()) {
            Word s=evidence[pos-2][0];
            if (s<m.launch.size()) for (Word id:m.launch[s]) {
                const Contact &c=m.memory.contacts[id-1];
                auto &p=waiting[c.probe];
                const auto &old=m.memory.contacts[p.contact ? p.contact-1 : id-1];
                Word priority=promote(c.wins,old.wins,c.losses,old.losses);
                if (capture(pos-2<evidence.size(),pos>=3,p.contact!=0,priority))
                    p={id,Word(pos-2)};
            }
        }
        // Oldest source first. Projected and real launches stay distinguishable.
        next.clear();
        active.push_back({0,0,external});
        for (auto a:active) {
            auto link=m.advance.find(address(a.path,symbol));
            if (link!=m.advance.end()) next.push_back({link->second,a.length+1,a.external});
        }
        active.swap(next);
    }

    Decision predict() {
        Decision d{};
        if (projected.empty()) d.local=m.local.predict(evidence);
        else {
            // Query the transition graph in a hypothetical history. The
            // independent forecast channel has no new external observation.
            Word base=absent;
            Word proposed=m.local.observed.predict(projected,base);
            d.local={base,proposed,absent,absent,proposed,0};
        }
        auto it=waiting.find(current().back()[0]);
        if (it!=waiting.end()) {
            d.contact=it->second.contact;
            const auto &c=m.memory.contacts[d.contact-1];
            d.source=c.source;
            d.age=Word(current().size()-1-it->second.position);
            d.gap=c.answer;
            assert(d.age>=2 && evidence[it->second.position][0]==c.source);
        }
        Word candidate=offer(d.local.answer,d.gap,((mask>>1)&1) & (d.contact!=0));
        d.answer=candidate;
        for (auto a:active) {
            Word r=m.memory.paths[a.path].reply;
            if (!r) continue;
            const auto &reply=m.memory.replies[r];
            Word present=m.support.count(address(r,candidate));
            Word override_ok=review(present,promote(reply.count,1,0,0),same(candidate,d.local.frequency));
            if (override_ok) {
                d.path=a.path;
                d.length=a.length;
                d.external=a.external;
                d.suggested=reply.best;
                d.present=present;
                d.answer=offer(candidate,d.suggested,mask&1);
                break;
            }
        }
        return d;
    }
};

void read(istream &in,const string &dir,const string &path,bool generate,Word mask) {
    Machine m(dir);
    ofstream out(path,ios::binary);
    ofstream trace(path+".trace",ios::binary);
    while (in.peek()!=EOF) {
        State state(m,mask);
        for (;;) {
            Decision d=state.predict();
            if (!generate) put(out,d);
            Word next=get<Word>(in);
            if (!next) break;
            state.step(next,true,d.local.answer);
        }
        if (!generate) continue;
        const Tape original=state.evidence;
        vector<Word> emitted;
        map<Tape,uint64_t> visited;
        uint64_t entry=0;
        Word status;
        for (;;) {
            // After two emissions all external launches have matured. The
            // gap latches then stay fixed. The raw suffix and provenance
            // reconstruct every live path, including its launch origin.
            const auto &t=state.current();
            size_t length=min(t.size(),size_t(m.local.observed.depth));
            Tape key;
            for (size_t j=t.size()-length;j<t.size();++j)
                key.push_back({t[j][0],j<state.evidence.size()});
            key.push_back({absent,Word(min(size_t(2),emitted.size()))});
            auto [it,fresh]=visited.emplace(std::move(key),emitted.size());
            if (!fresh) { status=2; entry=it->second; break; }
            Decision d=state.predict();
            put(trace,d);
            if (!d.answer || d.answer==absent) {status=d.answer==absent; break;}
            emitted.push_back(d.answer);
            state.step(d.answer,false);
        }
        assert(state.evidence==original);
        put(out,status);
        put(out,entry);
        dump(out,emitted);
    }
}
} // namespace delayed

int main(int argc,char **argv) {
    if (argc!=4 && argc!=6) throw runtime_error("mode tape run [output mask]");
    ifstream in(argv[2],ios::binary);
    if (!in) throw runtime_error("missing input");
    string mode=argv[1],dir=argv[3];
    if (mode=="local") train(in,dir+"/local",true);
    else if (mode=="learn") delayed::learn(in,dir);
    else if (argc==6 && (mode=="forced" || mode=="free"))
        delayed::read(in,dir,argv[4],mode=="free",stoul(argv[5]));
    else throw runtime_error("invalid mode");
}
