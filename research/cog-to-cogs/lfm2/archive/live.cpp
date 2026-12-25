// Re-execute the frozen all-line opening, the native source comparison and
// the same token circuit locally. No archived winners or teacher inputs.
#define main original_entry
#include "aligned.cpp"
#undef main
#include <chrono>
#include <cctype>

extern "C" {
void init_models(const char *,const char *);
void release_models();
void rank_inputs(const char *,const char *,const char *,int *);
const int *make_prompt(const char *,const char *,const char *,int *);
int piece(int id,char *dst,int size);
int next_winner(int);
}

using namespace direct;
using Bit=uint8_t;
using Level=vector<Bit>;
using Steps=vector<array<int,5>>;
using Timer=chrono::steady_clock;
long long nanos(Timer::time_point t) {
    return chrono::duration_cast<chrono::nanoseconds>(Timer::now()-t).count();
}

// Fixed compiled tap list. See pulse.Circuit._evaluate. A tap is the same
// two-arrival observation addressed at delay 2 (AND) or delay 3 (XOR).
struct Switches {
    int inputs;
    vector<array<int,3>> ops;
    vector<int> outputs;
    explicit Switches(istream &in) {
        int n,m;
        assert(in>>inputs>>n>>m);
        for(int i=0;i<n;i++) {
            int a,b,t;
            assert(in>>a>>b>>t);
            assert(a>=0 && b>=0 && a<2+inputs+i && b<2+inputs+i && (t==2||t==3));
            ops.push_back({a,b,t});
        }
        for(int i=0;i<m;i++) {
            int k;
            assert(in>>k && k>=0 && k<2+inputs+n);
            outputs.push_back(k);
        }
    }
    Level run(Level v) const {
        assert(int(v.size())==inputs);
        v.reserve(2+inputs+ops.size());
        v.insert(v.begin(),{0,1});
        for(auto [i,j,t]:ops) v.push_back(t==2?(v[i]&v[j]):(v[i]^v[j]));
        Level z;
        for(int k:outputs) z.push_back(v[k]);
        return z;
    }
};

void pins(Level &v,int x,int n) {
    assert(x>=0 && (x>>n)==0);
    for(int i=0;i<n;i++) v.push_back((x>>i)&1);
}

// Simple lossless adapter for this ASCII observation panel. Save the byte
// and source corresponding to each unit, including punctuation.
Text split(const string &s,vector<pair<int,int>> &addr,int doc) {
    Text t;
    auto isword=[](unsigned char ch){return isalnum(ch)||ch=='_';};
    for(int i=0;i<int(s.size());) {
        assert((unsigned char)s[i]<128);
        if(isspace(s[i])) {++i;continue;}
        addr.emplace_back(doc,i);
        Units u;
        bool w=isword(s[i]);
        do {u.push_back(1+tolower(s[i++]));} while(w && i<int(s.size()) && isword(s[i]));
        t.push_back(u);
    }
    return t;
}

struct Observation {
    int chosen,unit,doc,offset,at,enabled;
    vector<int> ids;
    Observation(Learner &learner,const string &q,const string *docs,const int *scores,
                const Switches &rank,const int *prompt,const int *parts) {
        vector<pair<int,int>> addr,unused;
        Text story=split(docs[0],addr,0);
        auto b=split(docs[1],addr,1);
        story.insert(story.end(),b.begin(),b.end());
        Memory m(learner.lex,story);
        Question query(m,split(q,unused,-1),"full");
        Word best=absent;
        Key peak=0;
        for(Word i=0;i<m.lines.size();++i) {
            Positions pos(query,i);
            Word j=learner.start.choose(pos.size(),[&](Word k){return pos.word(k);});
            Key v=learner.start.score(pos.word(j));
            if(best==absent || better(v,peak)) {
                best=i;
                peak=v;
                unit=j;
            }
        }
        chosen=best;
        tie(doc,offset)=addr.at(m.offset.at(chosen)+unit);
        Level v;
        for(int i=0;i<2;i++) pins(v,scores[i],26);
        v.push_back(0);
        enabled=same32(rank.run(v).at(0),doc);
        string s;
        at=-1;
        for(int j=parts[doc*2];j<parts[2*doc+1];++j) {
            int x=prompt[j];
            assert(x!=7 && x!=2);
            char buf[1024];
            int n=piece(x,buf,sizeof buf);
            if(int(s.size())<=offset && offset<int(s.size())+n) at=ids.size();
            s.append(buf,n);
            ids.push_back(x);
        }
        assert(s==docs[doc] && at>=0);
    }
};

Steps generate(const Observation &obs,const Switches &net,bool on,long long &gate) {
    int n=obs.ids.size();
    Level active(n),addr(n);
    addr.at(obs.at)=1;
    Bit live=0,done=0;
    int prev=-1;
    Steps steps;
    gate=0;
    for(;;) {
        int g=next_winner(prev), y=g;
        Bit hit=0;
        if(on) {
            auto t=Timer::now();
            Level v;
            for(int x:obs.ids) v.push_back(prev==x);
            for(int x:obs.ids) v.push_back(g==x);
            v.insert(v.end(),active.begin(),active.end());
            v.insert(v.end(),addr.begin(),addr.end());
            v.insert(v.end(),n,1);
            v.insert(v.end(),{live,done,0,0,Bit(obs.enabled)});
            pins(v,g,16);
            for(int x:obs.ids) pins(v,x,16);
            Level z=net.run(move(v));
            assert(int(z.size())==19+2*n);
            y=0;
            for(int k=0;k<16;k++) y|=z[k]<<k;
            hit=z[16];live=z[17];done=z[18];
            active.assign(z.begin()+19,z.begin()+19+n);
            addr.assign(z.begin()+19+n,z.end());
            gate+=nanos(t);
        }
        assert((g==7)==(y==7));
        steps.push_back({g,y,hit,live,done});
        if(y==7) break;
        prev=y;
    }
    return steps;
}

int main(int argc,char **argv) {
    assert(argc==8);
    auto before=Timer::now();
    init_models(argv[1],argv[2]);
    Learner learner;
    learner.load(argv[3]);
    size_t base=learner.lex.words.size();
    ifstream net(argv[4]);
    Switches rank(net);
    int w;
    map<int,Switches> kernels;
    while(net>>w) kernels.try_emplace(w,net);
    assert(net.eof());
    auto init=nanos(before);
    ifstream tape(argv[5]);
    int start=stoi(argv[6]), count=stoi(argv[7]);
    string question,docs[2];
    for(int i=0;i<start+count;i++) {
        assert(getline(tape,question) && getline(tape,docs[0]) && getline(tape,docs[1]));
        if(i<start) continue;
        int s[2],parts[5];
        auto t=Timer::now();
        rank_inputs(question.c_str(),docs[0].c_str(),docs[1].c_str(),s);
        auto retrieval=nanos(t);
        const int *prompt=make_prompt(question.c_str(),docs[0].c_str(),docs[1].c_str(),parts);
        t=Timer::now();
        Observation obs(learner,question,docs,s,rank,prompt,parts);
        learner.lex.clear_private(base);
        auto opening=nanos(t);
        cout<<"["<<i<<","<<init<<","<<retrieval<<","<<opening<<",["<<s[0]<<","<<s[1]<<"],["
            <<obs.chosen<<","<<obs.unit<<","<<obs.doc<<","<<obs.offset<<","<<obs.at<<","<<obs.enabled<<"],[";
        for(int k=0;k<parts[4];++k) cout<<(k?",":"")<<prompt[k];
        cout<<"]";
        // Reverse execution order on alternating inputs; each path has its own
        // complete prefill and decodes to EOG even if their prefixes agree.
        for(int j=0;j<2;++j) {
            bool on=j^(i&1);
            long long gate;
            t=Timer::now();
            Steps a=generate(obs,kernels.at(obs.ids.size()),on,gate);
            cout<<",["<<on<<","<<nanos(t)<<","<<gate<<",[";
            for(size_t k=0;k<a.size();++k) {
                auto [g,y,h,l,d]=a[k];
                cout<<(k?",":"")<<"["<<g<<","<<y<<","<<h<<","<<l<<","<<d<<"]";
            }
            cout<<"]]";
        }
        cout<<"]"<<endl;
    }
    release_models();
    return 0;
}
