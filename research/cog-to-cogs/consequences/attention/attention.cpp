// Sparse clock for the learned selector. No word identity enters a credit address.
#include "network.h"

namespace attention {
constexpr Word match=1, gap=2, binding=4, unconditional=8;
struct Votes { Word left=0, right=0; };
struct Entry { Word broad, fine; Votes votes; };
struct Trial { Word broad, fine, left, right; };
struct Decision {
    Word local, matched, carried, after_gap, episode, answer;
    Word source, age, length, position, depth, contests;
};
static_assert(sizeof(Decision)==48 && sizeof(Entry)==16);

Word ahead(Word a, Word b) { return promote(a,b,0,0); }
Word stable(Word a, Word b) { return ahead(a,increment(b)); }
Word relationship(Word a,Word b) {
    return ahead(a,b) | (ahead(b,a)<<1) | (ahead(a,1)<<2) | (ahead(b,1)<<3)
        | (same(a,0)<<4) | (same(b,0)<<5);
}

struct Selector {
    unordered_map<Address,Votes,Index> cells;
    vector<Trial> latched;
    uint64_t trials=0, decisive=0;

    Votes read(Word broad,Word fine) const {
        auto it=cells.find(address(broad,fine));
        return it==cells.end() ? Votes{} : it->second;
    }

    Word choose_side(Word role,Word mask,Word broad,Word fine,Word incumbent,Word proposal) {
        assert(fine && incumbent!=proposal);
        latched.push_back({broad,fine,incumbent,proposal});
        Votes a=read(broad,fine), b=read(broad,0);
        Word use=admit(bool(mask&role),bool(mask&unconditional),stable(a.right,a.left),
                       stable(a.left,a.right),stable(b.right,b.left));
        return choose(incumbent,proposal,1-use);
    }

    void teach(Word y) {
        for (const Trial &t:latched) {
            Word result=credit(t.left,t.right,y);
            ++trials;
            if (!result) continue;
            ++decisive;
            for (Word k:{0u,t.fine}) {
                auto &v=cells[address(t.broad,k)];
                v.left=offer(v.left,increment(v.left),result&1);
                v.right=offer(v.right,increment(v.right),result>>1);
            }
        }
    }

    void save(const string &folder) const {
        vector<Entry> entries;
        for (const auto &[key,v]:cells) entries.push_back({Word(key>>32),Word(key),v});
        sort(entries.begin(),entries.end(),[](const Entry &a,const Entry &b){
            return address(a.broad,a.fine)<address(b.broad,b.fine);
        });
        ofstream out(folder+"/credit.bin",ios::binary);
        dump(out,entries);
    }

    void load(const string &folder) {
        vector<Entry> entries;
        ifstream in(folder+"/credit.bin",ios::binary);
        restore(in,entries);
        for (auto e:entries) cells.emplace(address(e.broad,e.fine),e.votes);
        assert(cells.size()==entries.size() && in.peek()==EOF);
    }
};

// A record can supply a value only after it has been externally observed.
// Indices in the row start at one; index zero is the silent reset.
struct Episode {
    Word value=absent, length=0, position=0;
    void retrieve(const Tape &h,size_t known) {
        for (size_t j=1;j+1<known;++j) {
            Word n=0;
            while (n<j && h[j-n][0]!=absent && same(h[j-n][0],h[h.size()-1-n][0]))
                n=increment(n);
            Word answer=h[j+1][0];
            Word valid=ahead(n,0)&(1-same(answer,absent));
            Word take=replace_binding(valid,length!=0,ahead(n,length),same(n,length));
            length=offer(length,n,take);
            value=offer(value,answer,take);
            position=offer(position,Word(j+1),take);
        }
    }
};

struct Clocked {
    Bank &bank;
    Selector &selector;
    vector<Word> context;

    Clocked(Bank &b,Selector &s):bank(b),selector(s) {}

    Word count(Word id,Word y) const {
        auto it=bank.counters.find(address(id,y));
        return it==bank.counters.end() ? 0 : bank.edges[it->second].count;
    }

    Word contest(const Tape &h,size_t known,Word mask,Word role,Word a,Word b,Word depth,Word length=0) {
        if (b==absent || same(a,b)) return a;
        if (a==absent) return offer(a,b,bool(mask&role));
        assert(depth);
        const Word root=context[0];
        if (role!=match) {
            while (depth>1 && !(count(context[depth-1],a) || count(context[depth-1],b))) --depth;
        }
        Word node=context[depth-1];
        Word ca=count(node,a), cb=count(node,b);
        Word total=bank.totals[node];
        assert(total && ca+cb<=total);
        Word seen_a=0,seen_b=0;
        for (size_t j=1;j<known;++j) {
            seen_a=offer(seen_a,1,same(h[j][0],a));
            seen_b=offer(seen_b,1,same(h[j][0],b));
        }
        Word broad=role | (relationship(ca,cb)<<3)
            | (relationship(count(root,a),count(root,b))<<9)
            | (seen_a<<15) | (seen_b<<16) | (ahead(depth,1)<<17)
            | (same(total,bank.cells[node].peak)<<18) | (ahead(length,1)<<19);
        Word fine=width(total) | (width(ca)<<6) | (width(cb)<<12) |
                  (width(depth)<<18) | (width(length)<<24);
        return selector.choose_side(role,mask,broad,fine,a,b);
    }

    Decision predict(const Tape &h,size_t known,Word local,Word carried,Word source,Word age,Word mask) {
        selector.latched.clear();
        context.clear();
        auto first=bank.links.find(address(0,h.back()[0]));
        if (first!=bank.links.end()) context.push_back(first->second);
        Word decision=local,depth=0;
        for (const Contest &c:bank.pending) {
            context.push_back(c.id);
            Word n=Word(context.size());
            Word next=contest(h,known,mask,match,decision,c.right,n);
            if (!same(next,decision)) depth=n;
            decision=next;
        }
        Word n=Word(context.size());
        Word after=contest(h,known,mask,gap,decision,carried,n);
        Episode e;
        e.retrieve(h,known);
        Word final=contest(h,known,mask,binding,after,e.value,n,e.length);
        return {local,decision,carried,after,e.value,final,source,age,e.length,e.position,
                depth,Word(selector.latched.size())};
    }
};

void train_attention(istream &in,const string &run,const string &out) {
    ifstream previous(run+"/local/commitments.bin",ios::binary);
    ifstream reports(run+"/reports.bin",ios::binary);
    vector<delayed::Record> gaps(1);
    while (reports.peek()!=EOF) {
        auto g=get<delayed::Record>(reports);
        if (g.position>=gaps.size()) gaps.resize(g.position+1);
        assert(!gaps[g.position].position);
        gaps[g.position]=g;
    }
    ofstream log(out+"/choices.bin",ios::binary);
    Bank bank(0);
    Selector selector;
    Clocked clock(bank,selector);
    vector<Word> truth{absent};
    Tape tape{reset_pair},row{reset_pair};
    uint64_t hits=0,local=0,gains=0,losses=0;
    while (in.peek()!=EOF) {
        Word t=Word(truth.size());
        Forecast prior=get<Forecast>(previous);
        Word base=absent,observed=bank.predict(row,base);
        assert(base==prior.frequency && observed==prior.observed);
        Word carried=absent,source=absent,age=0;
        if (row.size()>1) {
            const auto &g=gaps.at(t);
            assert(g.position==t);
            carried=g.guess;
            source=g.source;
            if (g.ready) {
                size_t i=1;
                while (i<row.size() && row[i][0]!=source) ++i;
                assert(i+2<row.size());
                age=Word(row.size()-1-i);
            }
        }
        auto d=clock.predict(row,row.size(),prior.answer,carried,source,age,7);
        put(log,d);
        Word y=get<Word>(in);
        selector.teach(y);
        tape.push_back(row.back());
        truth.push_back(y);
        bank.teach(tape,truth,true);
        hits+=d.answer==y;
        local+=prior.answer==y;
        gains+=d.answer==y && prior.answer!=y;
        losses+=d.answer!=y && prior.answer==y;
        if (y) row.push_back({y,prior.answer});
        else row.resize(1);
    }
    assert(row.size()==1 && previous.peek()==EOF && hits+losses==local+gains);
    selector.save(out);
    rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage)) throw runtime_error("getrusage");
    ofstream stats(out+"/training.json");
    stats << "{\"events\":" << truth.size()-1 << ",\"trials\":" << selector.trials
          << ",\"decisive\":" << selector.decisive << ",\"written\":" << selector.cells.size()
          << ",\"online_local\":" << local << ",\"online\":" << hits
          << ",\"gains\":" << gains << ",\"losses\":" << losses << ",\"peak_rss\":" << usage.ru_maxrss << "}\n";
}

void decode(istream &in,const string &run,const string &folder,const string &path,bool free,Word mask) {
    delayed::Machine m(run);
    Selector selector;
    selector.load(folder);
    Bank &bank=m.local.observed;
    ifstream counts(run+"/local/observed.bin",ios::binary);
    restore(counts,bank.edges);
    bank.counters.reserve(bank.edges.size());
    bank.totals.resize(bank.cells.size());
    for (Word k=1;k<bank.edges.size();++k) {
        auto &e=bank.edges[k];
        bank.counters.emplace(address(e.cell,e.target),k);
        bank.totals[e.cell]+=e.count;
    }
    Clocked clock(bank,selector);
    ofstream out(path,ios::binary),trace(path+".trace",ios::binary);
    while (in.peek()!=EOF) {
        delayed::State state(m,0);
        auto predict=[&]() {
            auto d=state.predict();
            return clock.predict(state.current(),state.evidence.size(),d.local.answer,d.gap,d.source,d.age,mask);
        };
        for (;;) {
            auto d=predict();
            if (!free) put(out,d);
            Word y=get<Word>(in);
            if (!y) break;
            state.step(y,true,d.local);
        }
        if (!free) continue;
        const Tape prompt=state.evidence;
        const size_t depth=max(size_t(bank.depth),prompt.size());
        map<Tape,uint64_t> visited;
        vector<Word> emitted;
        Word status=0;
        uint64_t entry=0;
        for (;;) {
            const Tape &h=state.current();
            Tape key;
            for (size_t j=h.size()-min(depth,h.size());j<h.size();++j)
                key.push_back({h[j][0],j<prompt.size()});
            key.push_back({absent,Word(min(size_t(2),emitted.size()))});
            auto [it,fresh]=visited.emplace(std::move(key),emitted.size());
            if (!fresh) {status=2;entry=it->second;break;}
            auto d=predict();
            put(trace,d);
            if (d.answer==absent || !d.answer) {status=d.answer==absent;break;}
            emitted.push_back(d.answer);
            state.step(d.answer,false);
        }
        assert(prompt==state.evidence);
        put(out,status);
        put(out,entry);
        dump(out,emitted);
    }
}
} // namespace attention

int main(int argc,char **argv) {
    if (argc!=5 && argc!=7) throw runtime_error("mode base run input [output mask]");
    ifstream in(argv[4],ios::binary);
    if (!in) throw runtime_error("missing tape");
    string mode=argv[1];
    if (mode=="train") attention::train_attention(in,argv[2],argv[3]);
    else if (argc==7 && (mode=="forced" || mode=="free"))
        attention::decode(in,argv[2],argv[3],argv[5],mode=="free",stoul(argv[6]));
    else throw runtime_error("mode");
}
