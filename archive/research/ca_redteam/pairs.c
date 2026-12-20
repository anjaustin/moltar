// Isolate query cost and separately charge for extra lessons. CPU only.
#define main original_driver
#include "../ca_work/bench.c"
#undef main

enum { GROUPS = 16, SETTINGS = 2*GROUPS };
typedef struct {
    int rev, rounds, length;
    Byte drive[4], words[16];
    Plane initial[CASES], end[CASES];
    Byte response[CASES][REQUESTS];
} Task;
static Task tasks[SETTINGS];

static Byte transpose(Byte x) {
    const int permutation[] = {0,4,2,6,1,5,3,7};
    Byte y = 0;
    for (int i = 0; i < CASES; ++i) y |= ((x >> i) & 1) << permutation[i];
    return y;
}

static void prepare(Task *a, int group, int side) {
    int o = group%2, k = group/2;
    int pre = k < 4 ? 1+k/2 : 0;
    a->rev = pre ? side ^ o : k%2;
    a->rounds = pre ? 0 : 2+2*side;
    a->length = k >= 6 ? 16 : REQUESTS;
    for (int t = 0; t < 4; ++t) a->drive[t] = o && t < 3 ? 2-t : t;
    const Byte tied[4] = {15,90,165,240};
    for (int i = 0; i < 16; ++i) {
        Byte x = pre == 1 ? tied[i%4] : pre == 2 ? (Byte)((i << 4) | (15-i)) : (Byte)(17*i);
        a->words[i] = o ? transpose(x) : x;
    }
    for (int j = 0; j < CASES; ++j) {
        Byte dummy = 0, live = 255;
        Plane scratch = 0;
        for (int t = 0; t < pre+a->rounds; ++t) {
            int d = a->drive[t];
            if (pre) learn(EVENTS, a->rev, d, samples[j][d], &a->initial[j], &dummy, NULL);
            learn(MASK, 0, d, samples[j][d], &scratch, &live, NULL);
        }
        for (int i = 0; i < a->length; ++i) {
            Byte x = pre && k%2 && i%64 == 63 ? 0 : a->words[i%16];
            a->response[j][i] = read_pair(MASK, 0, x, &scratch, live, NULL);
            if (!pre) CHECK(a->response[j][i] == 1+((x >> j) & 1));
        }
    }
}

__attribute__((noinline))
static Plane run_case(const Task *a, int rare, const Byte *triple, Plane state, Byte *out, Proof *p) {
    Byte dummy = 0;
    for (int t = 0; t < a->rounds; ++t) {
        int d = a->drive[t];
        learn(EVENTS, a->rev, d, triple[d], &state, &dummy, p);
    }
    for (int i = 0; i < a->length; ++i) {
        Byte x = rare && i%64 == 63 ? 0 : a->words[i%16];
        out[i] = read_pair(EVENTS, a->rev, x, &state, 0, p);
    }
    return state;
}

static int perturb(int group) { return group/2 < 4 && group/2%2; }

static void preflight(void) {
    for (int s = 0; s < SETTINGS; ++s) {
        Task *a = &tasks[s];
        prepare(a, s/2, s%2);
        for (int j = 0; j < CASES; ++j) {
            Byte values[REQUESTS];
            Proof p = {0};
            a->end[j] = run_case(a, perturb(s/2), samples[j], a->initial[j], values, &p);
            CHECK(!memcmp(values, a->response[j], a->length));
            if (s%2) CHECK(!memcmp(values, tasks[s-1].response[j], a->length));
            printf("check %d %d %016llx %llu %llu %016llx%016llx ", s,j,
                   (unsigned long long)p.hash, (unsigned long long)p.visits, (unsigned long long)p.copies,
                   (unsigned long long)(a->end[j] >> 64), (unsigned long long)a->end[j]);
            for (int i = 0; i < a->length; ++i) putchar('0'+values[i]);
            putchar('\n');
        }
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
        U64 times[SETTINGS][2];
        int gs[SETTINGS], sides[SETTINGS];
        for (int i = 0; i < SETTINGS; ++i) {
            int g = ((2*(b+1)+1)*(i/2)+(b+1)/2)%GROUPS;
            int side = (b+1+i+g)%2;
            gs[i] = g; sides[i] = side;
            const Task *a = &tasks[2*g+side];
            int repetitions = REQUESTS / a->length;
            Byte out[REQUESTS*CASES];
            Plane end[64*CASES];
            U64 wall = nano(CLOCK_MONOTONIC), cpu = nano(CLOCK_THREAD_CPUTIME_ID);
            for (int k = 0; k < repetitions*CASES; ++k) {
                int j = k%CASES;
                end[k] = run_case(a, perturb(g), samples[j], a->initial[j], out+k*a->length, NULL);
            }
            times[i][1] = nano(CLOCK_THREAD_CPUTIME_ID)-cpu;
            times[i][0] = nano(CLOCK_MONOTONIC)-wall;
            for (int k = 0; k < repetitions*CASES; ++k) {
                CHECK(!memcmp(out+k*a->length, a->response[k%CASES], a->length));
                CHECK(end[k] == a->end[k%CASES]);
            }
        }
        if (b >= 0)
            for (int i = 0; i < SETTINGS; ++i)
                printf("ns %d %d %d %d %llu %llu\n", b,i,gs[i],sides[i],
                       (unsigned long long)times[i][0], (unsigned long long)times[i][1]);
    }
    return 0;
}
