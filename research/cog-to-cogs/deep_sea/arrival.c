/* Offline clock for a fixed switching network. Each frame supplies input
 * port numbers and, optionally, one event whose outgoing copies are cut.
 * No recorded outputs, button meanings, score, or learning rule. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void require(int ok) {
    if (!ok) {
        fputs("Invalid schedule, pulse collision, or I/O error\n", stderr);
        exit(1);
    }
}

static uint32_t word(void) {
    uint32_t x;
    require(fread(&x, sizeof x, 1, stdin) == 1);
    return x;
}

typedef struct { uint32_t dest, next; } link;
typedef struct { uint32_t n, *drives; } port;
static uint32_t size, ticks, events, *queue, *length;
static uint8_t *present;

static void *array(size_t n, size_t bytes) {
    void *p = calloc(n, bytes);
    require(p != NULL);
    return p;
}

static void activate(uint32_t t, uint32_t site, uint8_t kind) {
    require(t < ticks && site < size);
    uint32_t key = t*size + site;
    if (present[key]) {
        require(present[key] == 1 && kind == 1);  /* two neighbors may merge */
        return;
    }
    present[key] = kind;
    queue[t*size + length[t]++] = site;
}

static void inject(uint32_t key) {
    require(key < events);
    activate(key/size, key%size, 2);
}

int main(void) {
    size = word();
    ticks = word();
    uint32_t copies = word(), inputs = word(), frames = word();
    require(size && size <= 50000 && ticks && ticks <= 50 && copies <= 50000 &&
            inputs && inputs <= 3000 && frames <= 1000000);
    events = size*ticks;
    queue = array(events, sizeof *queue);
    length = array(ticks, sizeof *length);
    present = array(events, 1);
    uint8_t *bits = array(size, 1), *taps = array(events, 1), *out = array(frames, 1);
    uint32_t *edges = array(2*size, sizeof *edges), *head = array(events, sizeof *head);
    link *links = array(copies+1, sizeof *links);
    port *ports = array(inputs, sizeof *ports);
    for (uint32_t i = 0; i < 2*size; ++i) {
        edges[i] = word();
        require(edges[i] <= size);  /* size denotes an open edge */
    }
    for (uint32_t i = 1; i <= copies; ++i) {
        uint32_t src = word(), dst = word();
        require(src < events && dst < events && src/size < dst/size);
        links[i] = (link){dst, head[src]};
        head[src] = i;
    }
    for (uint32_t n = word(); n; --n) {
        uint32_t key = word(), mask = word();
        require(key < events && mask <= 255);
        taps[key] |= mask;
    }
    for (uint32_t i = 0; i < inputs; ++i) {
        port *p = &ports[i];
        p->n = word();
        require(p->n <= size);
        p->drives = array(p->n+1, sizeof *p->drives);
        for (uint32_t j = 0; j < p->n; ++j) p->drives[j] = word();
    }
    for (uint32_t f = 0; f < frames; ++f) {
        uint32_t cut = word();
        for (int k = 0; k < 3; ++k) {
            uint32_t i = word();
            require(i < inputs);
            for (uint32_t j = 0; j < ports[i].n; ++j) inject(ports[i].drives[j]);
        }
        for (uint32_t t = 0; t < ticks; ++t) {
            for (uint32_t k = 0; k < length[t]; ++k) {
                uint32_t site = queue[t*size+k], key = t*size+site;
                present[key] = 0;
                out[f] |= taps[key];
                uint32_t dst = edges[2*site + bits[site]];
                bits[site] ^= 1;
                if (dst < size) activate(t+1, dst, 1);
                if (key == cut) {
                    require(head[key] != 0);
                    cut = UINT32_MAX;
                } else {
                    for (uint32_t i = head[key]; i; i = links[i].next) inject(links[i].dest);
                }
            }
            length[t] = 0;
        }
        require(cut == UINT32_MAX);  /* the requested source really fired */
    }
    require(getchar() == EOF && fwrite(out, 1, frames, stdout) == frames && !fflush(stdout));
    for (uint32_t i = 0; i < inputs; ++i) free(ports[i].drives);
    free(ports); free(links); free(head); free(edges); free(out); free(taps);
    free(bits); free(present); free(length); free(queue);
    return 0;
}
