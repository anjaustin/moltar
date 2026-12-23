/* Classify feasible reports by enumerating actual objects independently
 * of the equations used by the reader. Run with assertions enabled. */
#include "../../memory/facts.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static unsigned size(unsigned set) {
    unsigned n = 0;
    for (; set; set &= set-1) ++n;
    return n;
}

static unsigned feasible[9][9][9], hidden[9][9][9];

static void check(const char *a, const char *b, const char *c,
                  unsigned n, unsigned x, int possible) {
    const char *q = "How many hats does the Hall have, and how many are red?";
    char expected[128];
    snprintf(expected, sizeof(expected), "The Hall has %u hats in total. The Hall has %u red hats.", n, x);
    for (int flip = 0; flip < 2; ++flip) {
        fact_source src[] = {{flip ? b : a, 0}, {flip ? a : b, 0}, {c, 0}};
        fact_result r;
        fact_check(q, src, 3, 1, &r);
        assert(r.sources == 7);
        if (possible) assert(r.reason == FACT_SUPPORTED && !strcmp(r.text, expected));
        else assert(r.reason == FACT_CONFLICT && !strcmp(fact_decision(&r, expected), "qualify"));
    }
}

int main(void) {
    for (unsigned a = 0; a < 256; ++a) {
        for (unsigned b = 0; b < 256; ++b) {
            unsigned n = size(a | b), x = size(a), y = size(b), overlap = size(a & b);
            feasible[n][x][y] = 1;
            if (hidden[n][y][overlap]) assert(hidden[n][y][overlap] == x+1);
            hidden[n][y][overlap] = x+1;
        }
    }
    char total[64], stock[100], rule[128];
    unsigned valid = 0, bad = 0;
    for (unsigned n = 0; n <= 8; ++n) {
        snprintf(total, sizeof(total), "The Hall has %u hats in total.", n);
        for (unsigned x = 0; x <= 8; ++x) {
            for (unsigned y = 0; y <= 8; ++y) {
                snprintf(stock, sizeof(stock), "The Hall has %u red hats and %u tall hats.", x, y);
                check(total, stock, "The red and tall groups cover all hats at the Hall. The number belonging to both groups is unknown.",
                      n, x, feasible[n][x][y]);
                if (feasible[n][x][y]) ++valid; else ++bad;
                /* Here x is the overlap, and the red group is withheld. */
                snprintf(stock, sizeof(stock), "The Hall holds %u tall hats.", y);
                snprintf(rule, sizeof(rule), "The tall and red groups cover all hats at the Hall. Exactly %u belong to both groups.", x);
                unsigned code = hidden[n][y][x];
                check(total, stock, rule, n, code ? code-1 : 0, code != 0);
                if (code) ++valid; else ++bad;
            }
        }
    }
    printf("%u feasible and %u inconsistent reports, each in two orders\n", valid, bad);
    return 0;
}
