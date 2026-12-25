#include "votes.h"

namespace direct {
struct Memory {
    Passage m;
    Lexicon &lex;
    vector<Units> lines;
    Units story, sentence, offset, rarity;
    Word prior = absent, turn = 0;
    explicit Memory(Lexicon &v, const Text &text): m(text), lex(v) {
        story = lex.encode(text);
        rarity.resize(lex.words.size());
        for (const auto &[key, postings] : m.postings)
            rarity[lex.ids.at(key)] = sub(width(Word(m.lines.size())), width(Word(postings.size())));
        for (const auto &line : m.lines) {
            offset.push_back(Word(sentence.size()));
            sentence.insert(sentence.end(), line.size(), Word(lines.size()));
            lines.push_back(lex.encode(line));
        }
        assert(!lines.empty() && story.size() == sentence.size());
    }
};

struct Question {
    Memory &mem;
    Units q;
    unordered_set<Word> keys;
    unordered_set<Address, Index> pairs;
    Word first, second, old = absent;
    Question(Memory &m, const Text &text, const string &arm): mem(m), q(m.lex.encode(text)),
        keys(q.begin(), q.end()), first(q.at(0)), second(q.size() > 1 ? q[1] : 0) {
        for (size_t j = 1; j < q.size(); ++j) pairs.insert(address(q[j-1], q[j]));
        string mode = arm == "reset" || arm == "questions" ? arm : "full";
        mem.m.prompt(text, mode, old);
        if (mode == "reset") { mem.prior = absent; mem.turn = 0; }
    }
    Word has(Word w) const { return Word(keys.count(w)); }
    Pins focus(Word i) const {
        const auto &line = mem.lines[i];
        Word n = 0, weight = 0, strongest = 0, bigrams = 0;
        Word prev = 0;
        for (Word w : line) {
            if (has(w)) {
                n = increment(n);
                weight = add32(weight, mem.rarity[w]);
                if (above(mem.rarity[w], strongest)) strongest = mem.rarity[w];
            }
            if (pairs.count(address(prev, w))) bigrams = increment(bigrams);
            prev = w;
        }
        Word gap = distance_key(mem.prior, i), hits = width(n), mass = width(weight);
        Word qs = width(mem.m.questions[i]), rs = width(mem.m.replies[i]);
        Word pos = width(i), length = width(Word(line.size()));
        Word lexical = same32(i, old);
        Pins f{pin(1, pos), pin(2, pos, width(mem.turn)), pin(3, gap), pin(4, gap, first),
               pin(5, length), pin(6, hits), pin(7, mass), pin(8, strongest), pin(9, width(bigrams)),
               pin(10, lexical), pin(11, qs), pin(12, rs), pin(13, hits, length), pin(14, gap, hits),
               pin(15, gap, mass), pin(16, gap, qs), pin(17, gap, rs), pin(18, gap, lexical),
               pin(19, first, lexical), pin(20, first, hits), pin(21, first, mass),
               pin(22, first, pos), pin(23, width(Word(q.size())), gap),
               pin(24, distance_key(mem.turn, i)), pin(25, first, length)};
        for (Word w : line) if (has(w)) f.push_back(pin(26, w));
        return f;
    }
    Pins route(Word i) const {
        const auto &line = mem.lines[i];
        Word overlap = 0, kinds = 0;
        for (Word w : line) {
            overlap = add32(overlap, has(w));
            kinds |= mem.lex.shape[w];
        }
        Word size = width(Word(q.size())), n = width(overlap);
        Pins f{pin(1), pin(2, first), pin(3, second), pin(4, first, second),
               pin(5, size), pin(6, first, size), pin(7, n), pin(8, first, n),
               pin(9, kinds), pin(10, first, kinds), pin(11, first, width(Word(line.size()))),
               pin(12, q.back()), pin(13, first, q.back()), pin(14, first, same32(i, old))};
        for (Word w : q) f.push_back(pin(15, w));
        return f;
    }
};

struct Positions {
    const Question &q;
    const Units &line;
    const Units &shape;
    Units left, right;
    explicit Positions(const Question &query, Word i): q(query), line(q.mem.lines[i]),
        shape(q.mem.lex.shape), left(line.size()), right(line.size()) {
        Word last = absent;
        for (Word j = 0; j < line.size(); ++j) {
            left[j] = distance_key(last, j);
            if (q.has(line[j])) last = j;
        }
        last = absent;
        for (size_t n = line.size(); n; --n) {
            Word j = Word(n-1);
            right[j] = distance_key(last, j);
            if (q.has(line[j])) last = j;
        }
    }
    Word size() const { return Word(line.size()); }
    Pins word(Word j) const {
        Word w = line[j], before = j ? line[j-1] : 0, after = j+1 < size() ? line[j+1] : 0;
        Word kind = shape[w], a = q.first, b = q.second;
        Word flags = q.has(w) | (q.has(before)<<1) | (q.has(after)<<2);
        Word pos = width(j), tail = width(size()-j-1);
        Word near = left[j] | (right[j]<<7);
        Word pattern = shape[before] | (kind<<3) | (shape[after]<<6);
        Word rarity = q.mem.rarity[w];
        return {pin(1,w), pin(2,before), pin(3,after), pin(4,kind), pin(5,pattern), pin(6,flags),
                pin(7,pos), pin(8,tail), pin(9,left[j]), pin(10,right[j]), pin(11,near),
                pin(12,a,w), pin(13,a,before), pin(14,a,after), pin(15,a,kind), pin(16,a,flags),
                pin(17,a,pos), pin(18,a,tail), pin(19,a,left[j]), pin(20,a,right[j]),
                pin(21,a,pattern), pin(22,b,kind), pin(23,b,flags), pin(24,b,before), pin(25,b,w),
                pin(26,kind,flags), pin(27,near,flags), pin(28,rarity), pin(29,a,rarity),
                pin(30,flags,pos), pin(31,width(Word(q.mem.lex.words[w].size()))),
                pin(32,q.has(w)), pin(33,a,q.has(w)), pin(34,b,after)};
    }
    Pins order(Word last, Word j) const {
        Word gap = distance_key(last, j), w = line[j];
        return {pin(1,gap), pin(2,gap,q.first), pin(3,gap,shape[w]), pin(4,gap,shape[line[last]]),
                pin(5,gap,q.has(w)), pin(6,line[last],w), pin(7,gap,width(j)), pin(8,w),
                pin(9,gap,line[last]), pin(10,gap,w)};
    }
    Pins more(Word start, Word last, bool opening) const {
        auto f = word(last);
        Word w = line[last], a = q.first, gap = distance_key(start,last);
        Word next = last+1 < size() ? line[last+1] : 0;
        f.insert(f.end(), {pin(35), pin(36,gap), pin(37,a,gap), pin(38,opening),
                           pin(39,a,opening), pin(40,w,opening), pin(41,w,next),
                           pin(42,line[start],gap), pin(43,shape[line[start]],gap),
                           pin(44,opening,shape[next]), pin(45,opening,q.has(next)),
                           pin(46,opening,next), pin(47,shape[w],shape[next])});
        return f;
    }
};
} // namespace direct
