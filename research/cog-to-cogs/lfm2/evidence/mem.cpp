// Independent passage reader. The only inference inputs are the frozen
// weights, the passage and the question. There is no draft or rival port.
#include "votes.h"

namespace evidence {
using namespace direct;
using Point = array<Word, 2>;

struct Observation {
    Units w, shape, stops, query;
    explicit Observation(istream &in, bool blind) {
        Word n = get<Word>(in);
        assert(n >= 2 && n < (1u << 20));
        for (Word i=0; i<n; ++i) {
            w.push_back(get<Word>(in));
            shape.push_back(get<Word>(in));
            stops.push_back(get<Word>(in));
            assert(w.back() && shape.back()<32 && stops.back()<=1);
        }
        Word m = get<Word>(in);
        for (Word i=0; i<m; ++i) query.push_back(get<Word>(in));
        if (blind) query.clear();
    }
};

struct Field {
    const Observation &o;
    const VotesBank &bank;
    Word n, first, second;
    Units found, prefix, prior, next, lines;
    vector<Pins> left, right;
    vector<Key> starts, ends, durations;
    // Per-input factor tables. All positions, including punctuation and
    // cross-sentence intervals, participate in the same tournament.
    array<Key,1024> corners{};
    array<Key,2048> mix{};
    array<bool,1024> cached{};
    Key peak=0, runner=0;
    Point best{}, other{};

    Field(const Observation &x, const VotesBank &votes) :
        o(x), bank(votes), n(Word(o.w.size())), first(o.query.empty()?0:o.query[0]),
        second(o.query.size()<2?0:o.query[1]), found(n), prefix(n+1),
        prior(n), next(n), lines(n), left(n), right(n), starts(n), ends(n), durations(n+1) {
        set<Word> keys(o.query.begin(),o.query.end());
        set<pair<Word,Word>> links;
        for (size_t j=1; j<o.query.size(); ++j) links.emplace(o.query[j-1],o.query[j]);
        for (Word i=0; i<n; ++i) {
            found[i]=Word(keys.count(o.w[i]));
            prefix[i+1]=add32(prefix[i],found[i]);
        }
        for (Word a=0, line=0; a<n; ++line) {
            Word b=a;
            do { ++b; } while (b<n && !o.stops[b-1]);
            set<Word> shared;
            Word pairs=0, last=absent;
            for (Word j=a; j<b; ++j) {
                lines[j]=line;
                prior[j]=last;
                if (found[j]) { last=j; shared.insert(o.w[j]); }
                if (j>a && links.count({o.w[j-1],o.w[j]})) pairs=increment(pairs);
            }
            last=absent;
            for (Word k=b; k>a; ) {
                Word j=--k;
                next[j]=last;
                if (found[j]) last=j;
            }
            Word hits=Word(shared.size()), size=width(b-a), index=width(line);
            Word matched=width(prefix[b]-prefix[a]), grams=width(pairs);
            Pins support{pin(1,index),pin(2,first,index),pin(3,size),pin(4,hits),
                pin(5,matched),pin(6,grams),pin(7,hits,size),pin(8,matched,size),
                pin(9,first,hits),pin(10,first,grams),pin(11,hits,grams),
                pin(12,hits,width(Word(o.query.size()))),pin(13,second,hits),
                pin(14,grams,size),pin(15,matched,grams)};
            for (Word v : shared) support.push_back(pin(16,v));
            for (Word j=a; j<b; ++j) {
                left[j]=edge(j,a,b,20);
                right[j]=edge(j,a,b,80);
                left[j].insert(left[j].end(),support.begin(),support.end());
                starts[j]=bank.score(left[j]);
                ends[j]=bank.score(right[j]);
            }
            a=b;
        }
        for (Word t=1; t<=n; ++t) durations[t]=bank.score(length(t));
        for (Word size=1; size<=width(n); ++size)
            for (Word hits=0; hits<=size; ++hits)
                for (Word split=0; split<2; ++split) {
                    Word id=index(size,hits,split);
                    mix[id]=bank.score(interior(size,hits,split));
                }
    }

    Pins edge(Word j, Word a, Word b, Word base) const {
        Word w=o.w[j], x=j>a?o.w[j-1]:0, y=j+1<b?o.w[j+1]:0;
        Word u=j>a?o.shape[j-1]:0, k=o.shape[j], v=j+1<b?o.shape[j+1]:0;
        Word pattern=u|(k<<5)|(v<<10), pos=width(j-a), tail=width(b-1-j);
        Word flags=found[j] | (j>a ? found[j-1]<<1:0) | (j+1<b ? found[j+1]<<2:0);
        Word l=prior[j]==absent?0:width(j-prior[j]), r=next[j]==absent?0:width(next[j]-j);
        Word near=l|(r<<5), t=base;
        return {pin(t++,w),pin(t++,x),pin(t++,y),pin(t++,x,w),pin(t++,w,y),
            pin(t++,k),pin(t++,u,k),pin(t++,k,v),pin(t++,pattern),pin(t++,pos),
            pin(t++,tail),pin(t++,l),pin(t++,r),pin(t++,near),pin(t++,flags),
            pin(t++,k,flags),pin(t++,pattern,flags),pin(t++,near,k),pin(t++,near,flags),
            pin(t++,first,w),pin(t++,first,x),pin(t++,first,y),pin(t++,first,k),
            pin(t++,first,pattern),pin(t++,first,pos),pin(t++,first,tail),pin(t++,first,flags),
            pin(t++,first,l),pin(t++,first,r),pin(t++,first,near),pin(t++,second,w),
            pin(t++,second,x),pin(t++,second,y),pin(t++,second,k),pin(t++,second,flags),
            pin(t++,second,pattern),pin(t++,k,x),pin(t++,k,y),pin(t++,u,w),pin(t++,v,w),
            pin(t++,pos,flags),pin(t++,tail,flags),pin(t++,pos,k),pin(t++,tail,k),
            pin(t++,first,k|(flags<<5)),pin(t++,second,k|(flags<<5)),
            pin(t++,first,u|(k<<5)),pin(t++,first,k|(v<<5)),pin(t++,found[j]),
            pin(t++,first,found[j]),pin(t++,second,found[j]),
            pin(t++,j>=a+2?o.w[j-2]:0),pin(t++,j+2<b?o.w[j+2]:0),
            pin(t++,width(prefix[j]-prefix[a]),width(prefix[b]-prefix[j+1]))};
    }

    Pins length(Word l) const {
        Word bin=width(l);
        return {pin(140,l),pin(141,bin),pin(142,first,l),pin(143,first,bin),
                pin(144,second,l),pin(145,second,bin),pin(146,width(Word(o.query.size())),bin)};
    }
    Pins ends_shape(Word id) const {
        return {pin(150,id),pin(151,first,id),pin(152,second,id)};
    }
    static Word index(Word size, Word hits, Word split) {
        assert(size<32 && hits<=size && split<2);
        return (size<<6)|(hits<<1)|split;
    }
    Pins interior(Word size, Word hits, Word split) const {
        return {pin(160,hits),pin(161,first,hits),pin(162,second,hits),pin(163,hits,size),
                pin(164,split),pin(165,split,size),pin(166,first,index(size,hits,split))};
    }
    Pins features(Point p) const {
        auto [a,b]=p;
        Pins f=left[a];
        for (const auto &part : {right[b-1],length(b-a),
                ends_shape((o.shape[a]<<5)|o.shape[b-1]),
                interior(width(b-a),width(prefix[b]-prefix[a]),lines[a]!=lines[b-1])})
            f.insert(f.end(),part.begin(),part.end());
        // At most one write of either sign to a given address per turn.
        assert(set<Key>(f.begin(),f.end()).size()==f.size());
        return f;
    }
    void scan(ostream *scores) {
        vector<Key> row;
        Units widths(n+1);
        for (Word t=0; t<=n; ++t) widths[t]=width(t);
        for (Word a=0; a<n; ++a) {
            row.clear();
            for (Word b=a+1; b<=n; ++b) {
                Word k=(o.shape[a]<<5)|o.shape[b-1];
                if (!cached[k]) {
                    corners[k]=bank.score(ends_shape(k));
                    cached[k]=true;
                }
                Word m=index(widths[b-a],widths[prefix[b]-prefix[a]],lines[a]!=lines[b-1]);
                Key s=sum(sum(starts[a],ends[b-1]),sum(durations[b-a],sum(mix[m],corners[k])));
                if (scores) row.push_back(s);
                if (!best[1] || better(s,peak)) {
                    other=best; runner=peak; best={a,b}; peak=s;
                } else if (!other[1] || better(s,runner)) {
                    other={a,b}; runner=s;
                }
            }
            if (scores) scores->write(reinterpret_cast<const char *>(row.data()),row.size()*sizeof(Key));
        }
        assert(best[1] && other[1] && !better(runner,peak));
        assert(bank.score(features(best))==peak && bank.score(features(other))==runner);
    }
};

void run(const string &mode, istream &in, const string &name, const string &model) {
    VotesBank bank;
    bool learn=mode=="train";
    assert(learn || mode=="read" || mode=="blind");
    ofstream tape(name+".trace",ios::binary);
    ofstream scores;
    if (!learn) {
        ifstream checkpoint(model,ios::binary);
        bank.load(checkpoint);
        assert(checkpoint.peek()==EOF);
        scores.open(name+".field",ios::binary);
    }
    Word count=get<Word>(in);
    assert(count>0 && count<8192);
    for (Word i=0; i<count; ++i) {
        Observation x(in,mode=="blind");
        Field f(x,bank);
        f.scan(learn?nullptr:&scores);
        put(tape,f.n); put(tape,f.best); put(tape,f.peak); put(tape,f.other); put(tape,f.runner);
        if (learn) {
            // Read the teacher only after the decision is on the tape.
            Word lo=get<Word>(in), hi=get<Word>(in), len=get<Word>(in);
            Units answer;
            for (Word t=0; t<len; ++t) answer.push_back(get<Word>(in));
            Point target{};
            bool hit=false;
            for (Word a=0; a+len<=f.n; ++a) {
                if (!equal(answer.begin(),answer.end(),x.w.begin()+a)) continue;
                Point option{a,a+len};
                if (option==f.best) hit=true;
                bool inside=lo<=a && a+len<=hi;
                if (!target[1] || (inside && !(lo<=target[0] && target[1]<=hi))) target=option;
            }
            if (target[1] && !hit) {
                bank.pending.emplace_back(f.features(target),true);
                bank.pending.emplace_back(f.features(f.best),false);
            }
            put(tape,target); put(tape,Word(hit));
            bank.close(count-i);
        }
    }
    assert(in.peek()==EOF && tape.good());
    if (learn) {
        ofstream checkpoint(model,ios::binary);
        bank.save(checkpoint);
        assert(checkpoint.good());
    } else assert(scores.good());
}
} // namespace evidence

int main(int argc, char **argv) {
    assert(argc==5);
    std::ifstream input(argv[2],std::ios::binary);
    assert(input.good());
    evidence::run(argv[1],input,argv[3],argv[4]);
}
