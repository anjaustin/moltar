/* Offline replay of a static schedule of switching sites, 512 copies in parallel.
 * Each row names the site and the preceding arrivals on its west and south
 * neighbors, plus an optional delayed copy or input pulse. Zero is silent.
 * No interpretation of the inputs or outputs, no callbacks, no early stop. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { WORDS = 8 };
typedef struct { uint64_t b[WORDS]; } plane;
typedef struct { uint32_t site, west, south, drive; } event;
typedef struct {
    uint32_t repeats, count, reads;
    event *rows;
    uint32_t *outputs;
} span;

static void require(int ok) {
    if (!ok) {
        fputs("Invalid clock archive, occupied drive, or I/O failure\n", stderr);
        exit(1);
    }
}

static void *array(size_t n, size_t width) {
    void *p = calloc(n ? n : 1, width);
    require(p != NULL);
    return p;
}

static void *load(size_t n, size_t width) {
    void *p = array(n, width);
    require(fread(p, width, n, stdin) == n);
    return p;
}

static uint32_t number(void) {
    uint32_t n;
    require(fread(&n, sizeof(n), 1, stdin) == 1);
    return n;
}

int main(void) {
    require(number() == 0x3141434d);
    const uint32_t sites = number(), inputs = number(), groups = number(), stages = number();
    require(sites && sites <= 300000 && inputs >= 2 && inputs <= 256 &&
            groups && groups <= 16 && stages && stages <= 4);
    plane *ports = load((size_t)inputs*groups, sizeof(plane));
    span *schedule = array(stages, sizeof(span));
    uint32_t limit = 0, samples = 0;
    for (uint32_t k = 0; k < stages; ++k) {
        span *s = schedule+k;
        s->repeats = number();
        s->count = number();
        s->reads = number();
        require(s->count <= 1000000 && s->repeats <= 64 && s->reads <= 256);
        s->rows = load(s->count, sizeof(event));
        s->outputs = load(s->reads, sizeof(uint32_t));
        for (uint32_t j = 0; j < s->count; ++j) {
            const event x = s->rows[j];
            require(x.site < sites && x.west < inputs+j && x.south < inputs+j &&
                    x.drive < inputs+j && (!x.west || x.west >= inputs) &&
                    (!x.south || x.south >= inputs));
        }
        for (uint32_t j = 0; j < s->reads; ++j)
            require(s->outputs[j] < inputs+s->count);
        if (s->count > limit) limit = s->count;
        samples += s->repeats*s->reads;
    }
    require(getchar() == EOF);
    plane *active = array(inputs+limit, sizeof(plane));
    plane *before = array(inputs+limit, sizeof(plane));
    plane *out = array(groups*samples, sizeof(plane));
    uint32_t pos = 0;
    uint64_t overlap = 0;
    for (uint32_t g = 0; g < groups; ++g) {
        plane *bits = array(sites, sizeof(plane));
        for (uint32_t k = 0; k < stages; ++k) {
            const span s = schedule[k];
            for (uint32_t r = 0; r < s.repeats; ++r) {
                /* Ports above 1 are one-shot inputs at the start of a span. */
                for (uint32_t j = 0; j < inputs; ++j)
                    active[j] = ports[(r && j > 1 ? 0 : j)*groups+g];
                for (uint32_t j = 0; j < s.count; ++j) {
                    const event x = s.rows[j];
                    for (int b = 0; b < WORDS; ++b) {
                        const uint64_t east = active[x.west].b[b] & before[x.west].b[b];
                        const uint64_t north = active[x.south].b[b] & ~before[x.south].b[b];
                        const uint64_t drive = active[x.drive].b[b];
                        const uint64_t pulse = east | north | drive;
                        overlap |= (east | north) & drive;
                        active[inputs+j].b[b] = pulse;
                        before[inputs+j].b[b] = bits[x.site].b[b];
                        bits[x.site].b[b] ^= pulse;
                    }
                }
                for (uint32_t j = 0; j < s.reads; ++j) out[pos++] = active[s.outputs[j]];
            }
        }
        free(bits);
    }
    require(!overlap && pos == samples*groups);
    require(fwrite(out, sizeof(plane), pos, stdout) == pos && !fflush(stdout));
    free(out);
    free(active);
    free(before);
    free(ports);
    for (uint32_t k = 0; k < stages; ++k) {
        free(schedule[k].outputs);
        free(schedule[k].rows);
    }
    free(schedule);
    return 0;
}
