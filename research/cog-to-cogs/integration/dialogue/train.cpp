#include "paths.h"

namespace dialogue {
void prepare(istream &in, const string &dir) {
    ofstream tape(dir+"/train.bin", ios::binary), types(dir+"/types.bin", ios::binary);
    ofstream selected(dir+"/attention.bin", ios::binary);
    map<Units, Word> ids;
    auto store = [&](const Text &text) {
        for (const auto &w : text) {
            auto [it, fresh] = ids.emplace(w, Word(ids.size()+1));
            if (fresh) { for (Word x : w) put(types, x); put(types, 0u); }
            put(tape, it->second);
        }
    };
    while (in.peek() != EOF) {
        Passage memory(read_text(in));
        while (get<Word>(in)) {
            Word choice;
            store(memory.prompt(read_text(in), "full", choice));
            put(selected, choice);
            auto answer = read_text(in);
            store(answer);
            put(tape, 0u);
            memory.vote(answer, memory.replies);
        }
    }
    ofstream stops(dir+"/stops.bin", ios::binary);
    for (char c : string(".?!,;:")) put(stops, ids[literal(string(1, c))]);
}

struct Trial { Keys x; Word offset; Units members; };
struct Case { Keys x; Word y, band; };

// Recover each original question. All prefix features and memberships
// are computed with the corpus frozen before the row. Credit at END.
vector<Case> examples(istream &in, const string &dir, Broad &model) {
    ifstream log(dir+"/commits.bin", ios::binary), stops(dir+"/stops.bin", ios::binary);
    ofstream cases(dir+"/cases.bin", ios::binary);
    model.stops = get<Stops>(stops);
    Corpus db;
    vector<Case> out;
    Word number = 0;
    while (in.peek() != EOF) {
        ++number;
        KV kv(db);
        Span span(model.stops);
        Units row;
        vector<Trial> pending;
        for (;;) {
            auto p = get<sets::Forecast>(log);
            Trial trial{};
            if (p.mass) {
                trial.x = span.features(db, p);
                trial.offset = Word(row.size());
                for (Word w : db.rows[p.row])
                    if (kv.novel(w) && db.weight(w)) trial.members.push_back(w);
                assert(trial.members.size() == p.size);
            }
            Word y = get<Word>(in);
            if (!y) break;
            if (p.mass && kv.novel(y)) pending.push_back(std::move(trial));
            kv.append(y, false);
            span.append(y);
            row.push_back(y);
        }
        for (const auto &trial : pending) {
            unordered_set<Word> members(trial.members.begin(), trial.members.end());
            Word band = 4;
            for (Word i = trial.offset;; ++i) {
                if (i == row.size()) { band = 0; break; }
                if (members.count(row[i])) break;
                Word b = span.boundary(row[i]);
                if (above(band, b)) band = b;
            }
            Word y = row[trial.offset];
            put(cases, number); put(cases, trial.x); put(cases, y); put(cases, uint8_t(band));
            put(cases, Word(db.index.size()-1));
            out.push_back({trial.x, y, band});
        }
        db.store(kv.order);
        Word x = 0;
        for (Word y : row) { db.edge(x, y); x = y; }
    }
    assert(log.peek() == EOF);
    model.vocab = Word(db.index.size()-1);
    model.cases = Word(out.size());
    assert(model.vocab < (1u << 24) && out.size() < (1u << 24));
    return out;
}

// For a binary objective maximizing L_hit^2/L + R_hit^2/R is equivalent
// to minimizing squared error. Cross products are bounded by 2*N^5.
void split(Broad &m, const vector<Case> &items, Word k, Word horizon) {
    if (horizon > 4 || items.size() < 2) return;
    array<array<Pair, 64>, 8> bins{};
    Word total = Word(items.size()), yes = 0;
    for (const auto &c : items) {
        Word hit = above(c.band, horizon-1);
        yes = add32(yes, hit);
        for (Word j = 0; j < 8; ++j) {
            auto &v = bins[j][c.x[j]];
            v[0] = increment(v[0]);
            v[1] = add32(v[1], hit);
        }
    }
    Wide num = 0, den = 1;
    Word balance = 0;
    for (Word j = 0; j < 8; ++j) {
        Word left = 0, hits = 0;
        for (Word cut = 0; cut < 64; ++cut) {
            auto v = bins[j][cut];
            if (!v[0]) continue;
            left = add32(left, v[0]);
            hits = add32(hits, v[1]);
            Word right = sub(total, left), rh = sub(yes, hits);
            if (!right) break;
            Wide a = plus_bits(product(product(hits, hits), right), product(product(rh, rh), left));
            Wide b = product(left, right);
            Wide first = product(a, den), second = product(num, b);
            Word small = above(left, right) ? right : left;
            if (greater_bits(first, second) || (!(first ^ second) && above(small, balance))) {
                num = a; den = b; balance = small;
                m.nodes[k] = {j+1, cut};
            }
        }
    }
    auto [field, cut] = m.nodes[k];
    if (!field) return;
    vector<Case> child[2];
    for (const auto &c : items) child[above(c.x[field-1], cut)].push_back(c);
    for (Word j = 0; j < 2; ++j) split(m, child[j], 2*k+j, horizon+1);
}

void fit(istream &in, const string &dir) {
    Broad m;
    auto items = examples(in, dir, m);
    split(m, items, 1, 1);
    for (auto &v : m.count) v.resize(m.vocab+1);
    for (const auto &c : items) {
        for (Word k : {0u, m.leaf(c.x)}) {
            Word &n = m.count[k][c.y];
            m.kinds[k] = add32(m.kinds[k], same32(n, 0));
            n = increment(n);
        }
    }
    m.save(dir);
    cout << "Broad cases: " << m.cases << ", vocabulary: " << m.vocab << '\n';
}
} // namespace dialogue

int main(int argc, char **argv) {
    if (argc != 4) throw runtime_error("prepare|ordered|sets|broad INPUT DIR");
    string mode = argv[1], dir = argv[3];
    ifstream in(argv[2], ios::binary);
    if (!in) throw runtime_error("missing training observations");
    if (mode == "prepare") dialogue::prepare(in, dir);
    else if (mode == "ordered") {
        ifstream types(dir+"/types.bin", ios::binary);
        gen::Model m;
        m.train(in, types, dir);
    } else if (mode == "sets") sets::learn(in, dir);
    else if (mode == "broad") dialogue::fit(in, dir);
    else throw runtime_error("unknown phase");
}
