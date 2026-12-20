// Reuse the recorded clock, teaching, event dispatch and scan unchanged.
// This entry point is a separate timing experiment, not the archived binary.
#define main original_driver
#include "../ca_work/bench.c"
#undef main
#include "fixed.h"

enum { FIXED = METHODS, WAYS, STREAMS = 4, GROUPS = STREAMS*2*WAYS };
enum { ORDERED, SHUFFLED, RESTRICTED, POSTPONED };
typedef Byte Questions[4][256];
typedef Byte Answers[CASES][REQUESTS];
static Questions queries[STREAMS][2];
static Answers oracle[STREAMS][2];
static Plane reference[STREAMS][2][2][CASES];
static const Byte narrow[2][4] = {{15,90,165,240}, {85,90,165,170}};

static void mix(Byte *v, int n, uint32_t *seed) {
    for (int i = n-1; i > 0; --i) {
        uint32_t s = *seed;
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        *seed = s;
        int k = (int)(s % (i+1));
        Byte tmp = v[i]; v[i] = v[k]; v[k] = tmp;
    }
}

static int index_of(int order, int t) {
    return order && t < 3 ? 2-t : t;
}

static void prepare(int block) {
    uint32_t seed = 0x37b41825u+(uint32_t)block;
    for (int t = 0; t < 4; ++t) {
        Byte v[256];
        for (int i = 0; i < 256; ++i) v[i] = (Byte)i;
        mix(v, 256, &seed);
        for (int o = 0; o < 2; ++o)
            for (int i = 0; i < 256; ++i) {
                queries[ORDERED][o][t][i] = queries[POSTPONED][o][t][i] = (Byte)i;
                queries[SHUFFLED][o][t][i] = v[i];
                queries[RESTRICTED][o][t][i] = narrow[o][i%4];
            }
    }
    // Outside the clocks: enumerate consistent logical pin identities.
    for (int w = 0; w < STREAMS; ++w)
        for (int o = 0; o < 2; ++o)
            for (int j = 0; j < CASES; ++j) {
                Byte ok[CASES];
                memset(ok, 1, sizeof ok);
                for (int t = 0; t < 4; ++t) {
                    Byte d = logical[index_of(o,t)];
                    for (int h = 0; h < CASES; ++h)
                        if (((d >> h) ^ (d >> j)) & 1) ok[h] = 0;
                    if (w == POSTPONED && t < 3) continue;
                    for (int k = w == POSTPONED ? 0 : t; k <= t; ++k)
                        for (int i = 0; i < 256; ++i) {
                            Byte x = queries[w][o][k][i], seen = 0;
                            for (int h = 0; h < CASES; ++h)
                                if (ok[h]) seen |= 1 << ((x >> h) & 1);
                            oracle[w][o][j][256*k+i] = seen;
                        }
                }
            }
}

static inline Byte fixed_pair(int r, Byte x, Plane *bits, Proof *p) {
    int high = fixed_run(bits, input[r][x], p);
    int low = fixed_run(bits, input[r][255 ^ x], p);
    return 2*high+low;
}

__attribute__((noinline))
static Plane execute(int w, int o, int method, int r, const Byte *triple, Byte *out, Proof *p) {
    Byte live = 255;
    Plane bits = 0;
    for (int t = 0; t < 4; ++t) {
        int d = index_of(o, t);
        learn(method == FIXED ? SCAN : method, r, d, triple[d], &bits, &live, p);
        if (w == POSTPONED && t < 3) continue;
        for (int k = w == POSTPONED ? 0 : t; k <= t; ++k)
            for (int i = 0; i < 256; ++i) {
                Byte x = queries[w][o][k][i];
                *out++ = method == FIXED ? fixed_pair(r, x, &bits, p)
                                         : read_pair(method, r, x, &bits, live, p);
            }
    }
    return bits;
}

static void preflight(void) {
    prepare(0);
    for (int w = 0; w < STREAMS; ++w)
        for (int o = 0; o < 2; ++o)
            for (int r = 0; r < 2; ++r)
                for (int j = 0; j < CASES; ++j) {
                    Proof ref = {0};
                    Plane end = 0;
                    for (int m = 0; m < WAYS; ++m) {
                        Proof p = {0};
                        Byte out[REQUESTS];
                        Plane got = execute(w, o, m, r, samples[j], out, &p);
                        CHECK(!memcmp(out, oracle[w][o][j], REQUESTS));
                        if (m == EVENTS) {
                            ref = p;
                            end = reference[w][o][r][j] = got;
                        } else if (m != MASK) {
                            CHECK(end == got && p.hash == ref.hash && p.visits == ref.visits && p.copies == ref.copies);
                        }
                    }
                    printf("check %d %d %d %d %016llx %llu %llu %016llx%016llx ", w,o,r,j,
                           (unsigned long long)ref.hash, (unsigned long long)ref.visits,
                           (unsigned long long)ref.copies, (unsigned long long)(end >> 64),
                           (unsigned long long)end);
                    for (int i = 0; i < REQUESTS; ++i) putchar('0'+oracle[w][o][j][i]);
                    putchar('\n');
                }
    fflush(stdout);
}

int main(void) {
    init(&teach, 34, 156, training_links);
    init(&ask, 11, 28, query_links);
    for (int i = 0; i < 92; ++i)
        for (int b = 0; b < 2; ++b)
            next_site[i][b] = transit((Plane)1 << i, (Plane)b << i);
    memcpy(samples, stimuli, sizeof samples);
    preflight();
    for (int b = -1; b < BLOCKS; ++b) {
        Byte groups[GROUPS];
        uint32_t seed = 0xa9c27f0eu+(uint32_t)b;
        for (int g = 0; g < GROUPS; ++g) groups[g] = (Byte)g;
        mix(groups, GROUPS, &seed);
        prepare(b);
        U64 times[GROUPS*2][2];
        for (int i = 0; i < GROUPS*2; ++i) {
            int g = groups[i/2], w = g/(2*WAYS), o = g/WAYS%2, method = g%WAYS;
            int r = (b+1+i+g)%2;
            Answers out;
            Plane ends[CASES];
            U64 wall = nano(CLOCK_MONOTONIC), cpu = nano(CLOCK_THREAD_CPUTIME_ID);
            for (int j = 0; j < CASES; ++j)
                ends[j] = execute(w,o,method,r,samples[j],out[j],NULL);
            times[i][1] = nano(CLOCK_THREAD_CPUTIME_ID)-cpu;
            times[i][0] = nano(CLOCK_MONOTONIC)-wall;
            CHECK(!memcmp(out, oracle[w][o], sizeof out));
            if (method != MASK) CHECK(!memcmp(ends, reference[w][o][r], sizeof ends));
        }
        if (b >= 0)
            for (int i = 0; i < GROUPS*2; ++i) {
                int g = groups[i/2];
                printf("ns %d %d %d %d %llu %llu\n", b,i,g,(b+1+i+g)%2,
                       (unsigned long long)times[i][0], (unsigned long long)times[i][1]);
            }
    }
    return 0;
}
