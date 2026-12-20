// Fixed, finite in-memory fixture. No driver calls, files, worker threads or
// arguments. The only external operations are clocks and writing the results.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef __uint128_t Plane;
typedef uint64_t U64;
typedef unsigned char Byte;
typedef struct { Byte t, src, later, dst; } Wire;
typedef struct { Byte first, limit; } Span;
typedef struct {
    int ticks, size;
    const Wire *wire;
    Span at[34], fan[34][92];
} Clock;
typedef struct { U64 hash, visits, copies; } Proof;
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"failure at %d\n",__LINE__); exit(1); } } while (0)
#define P(high, low) (((Plane)(high) << 64) | (Plane)(low))
#include "schedule.h"

enum { EVENTS, SCAN, MASK, METHODS };
enum { BETWEEN, LATE, BLANK, SETTLED, POLICIES };
enum { CASES = 8, REQUESTS = 1024, BLOCKS = 24 };
static Clock teach, ask;
static Plane next_site[92][2];
static Byte request[256], samples[CASES][4];
static Plane start_bits[2][CASES];
static Byte start_live[CASES], expected[POLICIES][CASES][REQUESTS];

static inline Plane transit(Plane a, Plane bits) {
    Plane n = a & ~bits;
    return ((a & bits & EAST) << 1) | ((n & NORTH1) << 1)
        | ((n & NORTH2) << 2) | ((n & NORTH3) << 3);
}

static void init(Clock *c, int ticks, int size, const Wire *w) {
    CHECK(ticks <= 34 && size <= 255);
    c->ticks = ticks; c->size = size; c->wire = w;
    int k = 0;
    for (int t = 0; t < ticks; ++t) {
        c->at[t].first = k;
        for (int i = 0; i < 92; ++i) {
            c->fan[t][i].first = k;
            while (k < size && w[k].t == t && w[k].src == i) {
                CHECK(w[k].later > t && w[k].later < ticks && w[k].dst < 92);
                ++k;
            }
            c->fan[t][i].limit = k;
        }
        c->at[t].limit = k;
    }
    CHECK(k == size);
}

static inline void add(Proof *p, Plane v) {
    p->hash = (p->hash ^ (U64)v) * UINT64_C(1099511628211);
    p->hash = (p->hash ^ (U64)(v >> 64)) * UINT64_C(1099511628211);
}

// Every active site is visited by EVENTS. SCAN uses word-parallel neighbor
// routing and samples every timed wire, including the zeros. Both share the
// clock, destination slots, input format, and all initial field bits.
static inline int run(int method, Plane *bits, const Clock *c, Plane *events, Proof *p) {
    Plane pending = 0, a = 0, b = *bits;
    for (int t = 0; t < c->ticks; ++t) {
        if (p) CHECK(!(pending & events[t]));
        a = pending | events[t];
        if (method == EVENTS) {
            pending = 0;
            for (Plane u = a; u; u &= u-1) {
                U64 lo = (U64)u;
                int i = lo ? __builtin_ctzll(lo) : 64+__builtin_ctzll((U64)(u >> 64));
                pending |= next_site[i][(b >> i) & 1];
                Span span = c->fan[t][i];
                for (int j = span.first; j < span.limit; ++j) {
                    Wire w = c->wire[j];
                    events[w.later] |= (Plane)1 << w.dst;
                    if (p) ++p->copies;
                }
            }
        } else {
            pending = transit(a, b);
            Span span = c->at[t];
            for (int j = span.first; j < span.limit; ++j) {
                Wire w = c->wire[j];
                Plane value = (a >> w.src) & 1;
                events[w.later] |= value << w.dst;
                if (p) p->copies += (U64)value;
            }
        }
        if (p) {
            CHECK(!(a & b & RECORDS));
            add(p, a); add(p, a ^ b); add(p, pending);
            p->visits += __builtin_popcountll((U64)a)+__builtin_popcountll((U64)(a >> 64));
        }
        b ^= a;
    }
    if (p) CHECK(!pending);
    *bits = b;
    return (a >> 67) & 1;
}

static inline void learn(int method, int reverse, int lesson, Byte triple,
                         Plane *bits, Byte *live, Proof *p) {
    if (method == MASK) {
        int high = __builtin_popcount(triple) >= 2;
        *live &= high ? logical[lesson] : ~logical[lesson];
        return;
    }
    Plane events[34];
    for (int t = 0; t < 34; ++t)
        events[t] = lesson_inputs[reverse][lesson][t] | votes[triple][t];
    run(method, bits, &teach, events, p);
}

static inline Byte read_pair(int method, int reverse, Byte x, Plane *bits, Byte live, Proof *p) {
    if (method == MASK) return 2*!!(live & x)+!!(live & ~x);
    int pair = 0;
    for (int inv = 0; inv < 2; ++inv) {
        Plane events[11] = {0};
        events[0] = events[1] = input[reverse][x ^ (255*inv)];
        pair = 2*pair+run(method, bits, &ask, events, p);
    }
    return pair;
}

// Only four triplets, a byte stream and public timing enter a fresh session.
// The two query-only controls use either zero state or actual prior training.
__attribute__((noinline))
static void session(int method, int policy, int reverse, const Byte *triples,
                    Plane bits, Byte live, Byte *out, Proof *p) {
    for (int j = 0; j < 4; ++j) {
        if (policy <= LATE) learn(method, reverse, j, triples[j], &bits, &live, p);
        int sweeps = policy == LATE ? (j == 3 ? 4 : 0) : 1;
        for (int k = 0; k < sweeps; ++k)
            for (int i = 0; i < 256; ++i)
                *out++ = read_pair(method, reverse, request[i], &bits, live, p);
    }
}

static void panel(int method, int policy, int reverse, Byte out[CASES][REQUESTS]) {
    for (int j = 0; j < CASES; ++j) {
        Plane b = policy == SETTLED ? start_bits[reverse][j] : 0;
        Byte live = policy == SETTLED ? start_live[j] : 255;
        session(method, policy, reverse, samples[j], b, live, out[j], NULL);
    }
}

static U64 nano(clockid_t clock) {
    struct timespec now;
    CHECK(clock_gettime(clock, &now) == 0);
    return (U64)now.tv_sec*1000000000+now.tv_nsec;
}

int main(void) {
    init(&teach, 34, 156, training_links);
    init(&ask, 11, 28, query_links);
    for (int i = 0; i < 92; ++i)
        for (int b = 0; b < 2; ++b)
            next_site[i][b] = transit((Plane)1 << i, (Plane)b << i);
    for (int i = 0; i < 256; ++i) request[i] = i;
    memcpy(samples, stimuli, sizeof samples);
    for (int j = 0; j < CASES; ++j) {
        start_live[j] = 255;
        for (int k = 0; k < 4; ++k) {
            Plane dummy = 0;
            learn(MASK, 0, k, samples[j][k], &dummy, &start_live[j], NULL);
            for (int r = 0; r < 2; ++r)
                learn(EVENTS, r, k, samples[j][k], &start_bits[r][j], NULL, NULL);
        }
    }
    Byte out[CASES][REQUESTS];
    for (int policy = 0; policy < POLICIES; ++policy) {
        panel(MASK, policy, 0, expected[policy]);
        for (int j = 0; j < CASES; ++j) {
            printf("answers %d %d ", policy, j);
            for (int i = 0; i < REQUESTS; ++i) putchar('0'+expected[policy][j][i]);
            putchar('\n');
        }
        for (int r = 0; r < 2; ++r) {
            for (int m = EVENTS; m <= SCAN; ++m) {
                for (int j = 0; j < CASES; ++j) {
                    Proof p = {0};
                    Plane b = policy == SETTLED ? start_bits[r][j] : 0;
                    session(m, policy, r, samples[j], b, 0, out[j], &p);
                    printf("trace %d %d %d %d %016llx %llu %llu\n", policy, r, m, j,
                           (unsigned long long)p.hash, (unsigned long long)p.visits,
                           (unsigned long long)p.copies);
                }
                CHECK(!memcmp(out, expected[policy], sizeof out));
            }
        }
    }
    fflush(stdout);
    // One untimed warm-up of every implementation/clock/layout combination.
    for (int b = -1; b < BLOCKS; ++b) {
        U64 results[24][2];
        for (int i = 0; i < 24; ++i) {
            int group = (i/2+(b+1)/2)%12;
            int policy = group/3, m = group%3, r = (i+b+1)%2;
            U64 start = nano(CLOCK_MONOTONIC), cpu = nano(CLOCK_THREAD_CPUTIME_ID);
            panel(m, policy, r, out);
            results[i][1] = nano(CLOCK_THREAD_CPUTIME_ID)-cpu;
            results[i][0] = nano(CLOCK_MONOTONIC)-start;
            CHECK(!memcmp(out, expected[policy], sizeof out));
        }
        if (b >= 0)
            for (int i = 0; i < 24; ++i)
                printf("ns %d %d %llu %llu\n", b, i,
                       (unsigned long long)results[i][0], (unsigned long long)results[i][1]);
    }
    return 0;
}
