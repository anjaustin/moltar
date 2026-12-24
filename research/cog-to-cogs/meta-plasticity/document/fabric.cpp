// The earlier fabric, with one addition: a carried document state.
// The sixteen most recent distinct units of the document challenge the
// answer of the path of addresses, through the same selection circuit.
// With challenges off, every record is the earlier fabric's record.
#include "local.h"
#include "court.h"

namespace meta {
using Scores = array<Word,4>;
enum : Word { INHERIT=0, MODE=1, RECENT=2, ERRMODE=3, CLASSES=8192, KEPT=16, NO_CHALLENGES=4 };

struct Err { Word best=absent, peak=0, first=0, total=0; };
struct Stop { Word id, inherited, cls, avail; array<Word,4> value; };
struct Challenge { Word cls, incumbent, proposal; };
struct Commit { Word answer, depth, source, selected; };
static_assert(sizeof(Err)==16 && sizeof(Commit)==16);

struct Fabric {
    Bank bank{0};
    RAM err_counters;
    vector<Edge> err_edges{{0,0,0,0}};
    vector<Err> err{{}};
    vector<Word> recent{absent};
    vector<Scores> policy{{}};
    vector<Scores> pooled=vector<Scores>(CLASSES);
    vector<Stop> path;
    // Document-conditioned outcomes: pair (kept unit, current input) -> outcome counts.
    RAM pair_links, pair_counters;
    vector<array<Word,2>> keys{{0,0}};  // The two units of each pair, for reloading.
    vector<Err> pairs{{}};
    vector<Edge> pair_edges{{0,0,0,0}};
    vector<Scores> doc=vector<Scores>(CLASSES);  // [0] keep the answer, [1] accept the challenge.
    vector<Word> kept;
    vector<Challenge> pending;
    Word mask=0, last_source=2, last_selected=0;
    uint64_t credits=0, decisive=0, tallies=0, contests=0, accepted=0, doc_decisive=0;
    array<uint64_t,3> source{};
    array<uint64_t,4> chosen{};

    bool challenges() const { return !(mask&NO_CHALLENGES); }

    void grow() {
        if (err.size()<bank.cells.size()) err.resize(bank.cells.size());
        if (recent.size()<bank.cells.size()) recent.resize(bank.cells.size(),absent);
        if (policy.size()<bank.cells.size()) policy.resize(bank.cells.size());
    }

    Word count(Word id, Word y) const {
        auto it=bank.counters.find(address(id,y));
        return it==bank.counters.end() ? 0 : bank.edges[it->second].count;
    }

    // ERRMODE is written only by an outcome the entering value missed.
    void tally(Word id, Word y, Word time) {
        auto [k,fresh]=err_counters.try_emplace(address(id,y),Word(err_edges.size()));
        if (fresh) err_edges.push_back({id,y,0,time});
        Edge &e=err_edges[k->second];
        e.count=increment(e.count);
        Err &c=err[id];
        if (promote(e.count,c.peak,e.first,c.first)) { c.best=y; c.peak=e.count; c.first=e.first; }
        c.total=increment(c.total);
        ++tallies;
    }

    Word pair_count(Word id, Word y) const {
        auto it=pair_counters.find(address(id,y));
        return it==pair_counters.end() ? 0 : pair_edges[it->second].count;
    }

    void pair_tally(Word u, Word x, Word y, Word time) {
        auto [k,fresh]=pair_links.try_emplace(address(u,x),Word(pairs.size()));
        if (fresh) { pairs.push_back({}); keys.push_back({u,x}); }
        Word id=k->second;
        auto [e,new_edge]=pair_counters.try_emplace(address(id,y),Word(pair_edges.size()));
        if (new_edge) pair_edges.push_back({id,y,0,time});
        Edge &edge=pair_edges[e->second];
        edge.count=increment(edge.count);
        Err &c=pairs[id];
        if (promote(edge.count,c.peak,edge.first,c.first)) { c.best=y; c.peak=edge.count; c.first=edge.first; }
        c.total=increment(c.total);
    }

    // The most recent distinct units of the document, most recent first.
    void remember(Word x) {
        if (!x || x==absent) return;
        auto it=find(kept.begin(),kept.end(),x);
        if (it!=kept.end()) kept.erase(it);
        kept.insert(kept.begin(),x);
        if (kept.size()>KEPT) kept.pop_back();
    }

    Word predict(const Tape &tape) {
        path.clear();
        pending.clear();
        Word id=0, running=absent;
        for (auto it=tape.rbegin(); it!=tape.rend(); ++it) {
            auto link=bank.links.find(address(id,(*it)[0]));
            if (link==bank.links.end()) break;
            id=link->second;
            const Cell &c=bank.cells[id];
            Stop s; s.id=id; s.inherited=running;
            s.value={running,c.best,recent[id],err[id].best};
            const Word deeper=c.parent!=0;
            s.avail=Word(deeper && running!=absent) | Word(c.best!=absent)<<1
                   | Word(recent[id]!=absent)<<2 | Word(err[id].total!=0)<<3;
            const Word support=deeper && running!=absent ? count(id,running) : 0;
            s.cls=(deeper?0u:1u) | (width(bank.totals[id])<<1) | (width(support)<<7);
            path.push_back(s);
            const Scores &a=policy[s.id];
            const Scores &b=pooled[s.cls];
            const Word d=decide(a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3],
                                s.avail&1u,s.avail>>1&1u,s.avail>>2&1u,s.avail>>3&1u,
                                deeper?0u:1u,0u);
            last_source=(d>>2&1u)?0:(d>>3&1u)?1:2;
            last_selected=d&3u;
            ++source[last_source]; ++chosen[last_selected];
            running=s.value[last_selected];
            if (!c.split) break;
        }
        // The document challenges the answer of the path, most recent unit first.
        const Word x=tape.back()[0];
        if (challenges() && running!=absent && x && x!=absent) {
            for (Word k=0;k<kept.size();++k) {
                auto pair=pair_links.find(address(kept[k],x));
                if (pair==pair_links.end()) continue;
                Word proposal=pairs[pair->second].best;
                if (proposal==absent || proposal==running) continue;
                Word cls=Word(k==0) | (width(pairs[pair->second].total)<<1)
                     | (width(pair_count(pair->second,running))<<7);
                const Scores &s=doc[cls];
                // Only candidates 0 (the answer) and 1 (the challenge) are present.
                const Word d=decide(0,0,0,0,s[0],s[1],0,0,1u,1u,0u,0u,0u,0u);
                ++contests;
                pending.push_back({cls,running,proposal});
                if (d&1u) { ++accepted; running=proposal; last_source=3; }
            }
        }
        return running;
    }

    void teach(const Tape &tape, const vector<Word> &truth) {
        Word y=truth.back(), time=Word(tape.size()-1), x=tape.back()[0];
        for (const Stop &s:path) {
            Word hit=credit4(s.value[0],s.value[1],s.value[2],s.value[3],y,
                             s.avail&1u,s.avail>>1&1u,s.avail>>2&1u,s.avail>>3&1u);
            if (!hit) continue;
            ++decisive;
            for (Word j=0;j<4;++j) if (hit>>j&1u) {
                ++credits;
                if (!(mask&2u)) policy[s.id][j]=increment(policy[s.id][j]);
                if (!(mask&1u)) pooled[s.cls][j]=increment(pooled[s.cls][j]);
            }
        }
        bank.previous.push_back(0);
        bank.observe(tape,truth,time,0,1);
        grow();
        for (const Stop &s:path) {
            recent[s.id]=y;
            if (s.inherited!=y) tally(s.id,y,time);
        }
        if (!challenges()) return;
        for (const Challenge &c:pending) {
            if (y!=c.incumbent && y!=c.proposal) continue;
            ++doc_decisive;
            doc[c.cls][y==c.proposal]=increment(doc[c.cls][y==c.proposal]);
        }
        if (x && x!=absent) for (Word u:kept) pair_tally(u,x,y,time);
        if (y) remember(x); else kept.clear();
    }

    void save(const string &folder) const {
        ofstream out(folder+"/state.bin",ios::binary);
        if (!out) throw runtime_error("cannot write state");
        put(out,bank.depth); dump(out,bank.cells); dump(out,bank.totals);
        dump(out,err); dump(out,recent); dump(out,policy);
        dump(out,bank.edges); dump(out,bank.previous);
        ofstream group(folder+"/pooled.bin",ios::binary);
        dump(group,pooled);
        ofstream memory(folder+"/document.bin",ios::binary);
        dump(memory,keys); dump(memory,pairs); dump(memory,pair_edges); dump(memory,doc);
    }

    void load(const string &folder) {
        ifstream in(folder+"/state.bin",ios::binary);
        if (!in) throw runtime_error("missing state");
        bank.depth=get<Word>(in); restore(in,bank.cells); restore(in,bank.totals);
        restore(in,err); restore(in,recent); restore(in,policy);
        restore(in,bank.edges); restore(in,bank.previous);
        if (in.peek()!=EOF) throw runtime_error("trailing state");
        for (Word i=1;i<bank.cells.size();++i)
            bank.links.emplace(address(bank.cells[i].parent,bank.cells[i].input),i);
        for (Word k=1;k<bank.edges.size();++k)
            bank.counters.emplace(address(bank.edges[k].cell,bank.edges[k].target),k);
        for (Word k=1;k<err_edges.size();++k)
            err_counters.emplace(address(err_edges[k].cell,err_edges[k].target),k);
        ifstream group(folder+"/pooled.bin",ios::binary);
        restore(group,pooled);
        if (group.peek()!=EOF || pooled.size()!=CLASSES) throw runtime_error("class scores");
        ifstream memory(folder+"/document.bin",ios::binary);
        restore(memory,keys); restore(memory,pairs); restore(memory,pair_edges); restore(memory,doc);
        if (memory.peek()!=EOF || doc.size()!=CLASSES || keys.size()!=pairs.size()) throw runtime_error("document memory");
        for (Word k=1;k<keys.size();++k) pair_links.emplace(address(keys[k][0],keys[k][1]),k);
        for (Word k=1;k<pair_edges.size();++k)
            pair_counters.emplace(address(pair_edges[k].cell,pair_edges[k].target),k);
        if (pair_counters.size()+1!=pair_edges.size()) throw runtime_error("document index");
    }

    void print(ostream &out) const {
        uint64_t learned=0, classes=0, gated=0, doc_classes=0;
        for (const Scores &s:policy) learned+=(s[0]|s[1]|s[2]|s[3])!=0;
        for (const Scores &s:pooled) classes+=(s[0]|s[1]|s[2]|s[3])!=0;
        for (const Scores &s:doc) doc_classes+=(s[0]|s[1])!=0;
        for (const Err &e:err) gated+=e.total!=0;
        out << "\"addresses\":" << bank.cells.size()-1 << ",\"edges\":" << bank.edges.size()-1
            << ",\"depth\":" << bank.depth << ",\"divisions\":" << bank.divisions
            << ",\"redistributed\":" << bank.redistributed
            << ",\"gated_addresses\":" << gated << ",\"gated_edges\":" << err_edges.size()-1
            << ",\"tallies\":" << tallies << ",\"credits\":" << credits << ",\"decisive\":" << decisive
            << ",\"scored_addresses\":" << learned << ",\"scored_classes\":" << classes
            << ",\"pairs\":" << pairs.size()-1 << ",\"pair_edges\":" << pair_edges.size()-1
            << ",\"challenges\":" << contests << ",\"accepted\":" << accepted
            << ",\"challenge_decisive\":" << doc_decisive << ",\"scored_challenge_classes\":" << doc_classes
            << ",\"source\":[" << source[0] << ',' << source[1] << ',' << source[2] << ']'
            << ",\"chosen\":[" << chosen[0] << ',' << chosen[1] << ',' << chosen[2] << ',' << chosen[3] << ']';
    }
};

uint64_t hash_state(const Fabric &f) {
    uint64_t h=14695981039346656037ull;
    auto bytes=[&](const void *p,size_t n) {
        h^=n; h*=1099511628211ull;
        for (auto b=(const unsigned char *)p; n--; ) { h^=*b++; h*=1099511628211ull; }
    };
    const uint64_t sizes[5]={f.bank.cells.size(),f.bank.edges.size(),f.err_edges.size(),
                             f.pairs.size(),f.pair_edges.size()};
    bytes(sizes,sizeof sizes);
    bytes(f.bank.cells.data(),f.bank.cells.size()*sizeof(Cell));
    bytes(f.bank.edges.data(),f.bank.edges.size()*sizeof(Edge));
    bytes(f.err_edges.data(),f.err_edges.size()*sizeof(Edge));
    bytes(f.err.data(),f.err.size()*sizeof(Err));
    bytes(f.recent.data(),f.recent.size()*sizeof(Word));
    bytes(f.policy.data(),f.policy.size()*sizeof(Scores));
    bytes(f.pooled.data(),f.pooled.size()*sizeof(Scores));
    bytes(f.pairs.data(),f.pairs.size()*sizeof(Err));
    bytes(f.pair_edges.data(),f.pair_edges.size()*sizeof(Edge));
    bytes(f.doc.data(),f.doc.size()*sizeof(Scores));
    return h;
}

// limit, skip, mask and mark are zero unless an arm names them.
void train(istream &in,const string &out,Word limit,Word skip,const string &carried,
           Word mask,Word mark) {
    Fabric f; f.mask=mask;
    if (carried!="-") {
        ifstream group(carried,ios::binary);
        if (!group) throw runtime_error("missing class scores");
        restore(group,f.pooled);
        if (group.peek()!=EOF) throw runtime_error("trailing class scores");
    }
    Tape tape{reset_pair};
    vector<Word> truth{absent};
    ofstream log(out+"/answers.bin",ios::binary);  // Every committed answer, for paired counts.
    if (!log) throw runtime_error("cannot write answers");
    Word rows=0;
    uint64_t events[2]{},hits[2]{},mark_hash=0;
    bool second=false;  // Rows after the mark, the same rows in every arm.
    const auto start=Clock::now();
    while (in.peek()!=EOF) {
        tape.push_back(reset_pair);
        ++rows;
        if (limit && rows>limit) break;
        second = mark && rows>mark;
        for (;;) {
            // Commit, then reveal. The tape still ends with the previous input,
            // as in the original clock; the new pair follows the write.
            Word answer=f.predict(tape);
            Word y=get<Word>(in);
            if (y>=reset_prior || tape.size()>=reset_prior) throw runtime_error("tape word");
            truth.push_back(y);
            if (rows>skip) { ++events[second]; hits[second]+=answer==y; put(log,answer); f.teach(tape,truth); }
            else f.bank.previous.push_back(0);
            if (!y) break;
            tape.push_back({y,absent});
        }
        if (mark && rows==mark) mark_hash=hash_state(f);
        if (rows%5000==0) cout << "rows=" << rows << " events=" << tape.size()-1 << endl;
    }
    const auto end=Clock::now();
    log.close();
    f.save(out);
    ofstream(out+"/hashes.json") << "{\"mark\":" << (mark?to_string(mark_hash):"null")
        << ",\"final\":" << hash_state(f) << "}\n";
    rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage)) throw runtime_error("getrusage");
    ofstream stats(out+"/stats.json");
    stats << "{\"rows\":" << rows-(limit?1:0) << ",\"limit\":" << limit << ",\"skip\":" << skip
          << ",\"mask\":" << mask << ",\"mark\":" << mark
          << ",\"events_first\":" << events[0] << ",\"hits_first\":" << hits[0]
          << ",\"events_second\":" << events[1] << ",\"hits_second\":" << hits[1]
          << ",\"peak_rss\":" << usage.ru_maxrss
          << ",\"stream_ns\":" << chrono::duration_cast<chrono::nanoseconds>(end-start).count() << ",\"fabric\":{";
    f.print(stats);
    stats << "}}\n";
}

void infer(istream &in,const string &folder,const string &output,bool free_run) {
    Fabric f;
    f.load(folder);
    ofstream out(output,ios::binary);
    if (!out) throw runtime_error("cannot write decisions");
    const size_t depth=f.bank.depth;
    while (in.peek()!=EOF) {
        Tape tape{reset_pair};
        f.kept.clear();
        for (;;) {
            Word answer=f.predict(tape);
            Word x=tape.back()[0];
            if (!free_run) put(out,Commit{answer,Word(f.path.size()),f.last_source,f.last_selected});
            Word y=get<Word>(in);
            if (!y) break;
            f.remember(x);
            tape.push_back({y,answer});
        }
        if (!free_run) continue;
        // Only the read history and the carried document state advance.
        // No outcome, write or score update exists here.
        vector<Word> emitted;
        map<Tape,uint64_t> visited;
        uint64_t entry=0;
        Word status;
        for (;;) {
            // The carried state repeats with the history whenever this key repeats.
            Tape state(tape.end()-min(depth,tape.size()),tape.end());
            if (f.challenges()) {
                state.push_back({Word(f.kept.size()),0u});
                for (Word u:f.kept) state.push_back({u,0u});
            }
            auto [it,fresh]=visited.emplace(std::move(state),emitted.size());
            if (!fresh) { status=2; entry=it->second; break; }
            Word x=tape.back()[0];
            Word answer=f.predict(tape);
            if (!answer || answer==absent) { status=Word(answer==absent); break; }
            f.remember(x);
            emitted.push_back(answer);
            tape.push_back({answer,answer});
        }
        put(out,status);
        put(out,entry);
        dump(out,emitted);
    }
}
} // namespace meta

int main(int argc,char **argv) {
    if (argc<5) throw runtime_error("mode tape checkpoint output [limit skip class-scores mask mark]");
    string mode=argv[1];
    ifstream in(argv[2],ios::binary);
    if (!in) throw runtime_error("cannot open tape");
    if (mode=="train") {
        if (argc!=9) throw runtime_error("train needs limit, skip, class scores, mask and mark");
        auto number=[](const char *s) { return Word(stoul(s)); };
        meta::train(in,argv[3],number(argv[4]),number(argv[5]),argv[6],number(argv[7]),number(argv[8]));
    } else if (mode=="forced" || mode=="free") meta::infer(in,argv[3],argv[4],mode=="free");
    else throw runtime_error("invalid mode");
}
