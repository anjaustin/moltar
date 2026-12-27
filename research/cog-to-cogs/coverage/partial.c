/* Every size up to eight. Enumerate object membership, never solve a
 * cardinality equation here. -1 means "some", -2 means no assertion. */
#include "../../memory/facts.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static int sizes[256], possible[9][11][11][10];

static void enumerate(void) {
    for (int i = 1; i < 256; ++i) sizes[i] = sizes[i/2]+(i & 1);
    for (int a = 0; a < 256; ++a) {
        for (int b = 0; b < 256; ++b) {
            int n = sizes[a | b], common = sizes[a & b];
            int red[] = {sizes[a], -2, -1}, tall[] = {sizes[b], -2, -1};
            for (int i = 0; i < 2+!!a; ++i) {
                for (int j = 0; j < 2+!!b; ++j) {
                    int *answers = possible[n][red[i]+2][tall[j]+2];
                    answers[0] |= 1 << sizes[a];
                    answers[1+common] |= 1 << sizes[a];
                }
            }
        }
    }
}

static void statement(char *out, int count, const char *name) {
    if (count == -2) *out = 0;
    else if (count == -1) snprintf(out, 80, " The Hall has some %s hats.", name);
    else snprintf(out, 80, " The Hall has %d %s hats.", count, name);
}

int main(int argc, char **argv) {
    int diagnostic = argc == 2 && !strcmp(argv[1], "diagnose");
    assert(argc == 1 || diagnostic);
    enumerate();
    unsigned counts[3] = {0}, errors[3] = {0};
    const char *q = "How many hats does the Hall have, and how many are red?";
    for (int n = 0; n <= 8; ++n) {
        for (int x = -2; x <= 8; ++x) {
            for (int y = -2; y <= 8; ++y) {
                char red[80], tall[80], stock[240];
                statement(red, x, "red");
                statement(tall, y, "tall");
                snprintf(stock, sizeof(stock), "The Hall has %d hats in total.%s%s", n, red, tall);
                for (int z = -1; z <= 8; ++z) {
                    char rule[200] = "The red and tall groups cover all hats at the Hall. ";
                    if (z < 0) strcat(rule, "The number belonging to both groups is unknown.");
                    else snprintf(rule+strlen(rule), 90, "Exactly %d belong to both groups.", z);
                    int values = possible[n][x+2][y+2][z+1];
                    int kind = !values ? 0 : (values & (values-1)) ? 2 : 1;
                    ++counts[kind];
                    char expected[200], total[80], part[100];
                    snprintf(total, sizeof(total), "The Hall has %d hats in total.", n);
                    if (kind == 1) {
                        int value = 0;
                        while (!(values & (1 << value))) ++value;
                        snprintf(part, sizeof(part), "The Hall has %d red hats.", value);
                    } else strcpy(part, "The number of red hats cannot be determined.");
                    snprintf(expected, sizeof(expected), "%s %s", total, part);
                    int wrong = 0;
                    fact_result first;
                    for (int flip = 0; flip <= 1; ++flip) {
                        fact_source src[] = {{flip ? stock : rule, 0}, {flip ? rule : stock, 0}};
                        fact_result result;
                        fact_check(q, src, 2, 1, &result);
                        assert(result.sources == 3);
                        if (!flip) first = result;
                        else assert(first.reason == result.reason && !strcmp(first.text, result.text));
                        if (!kind) wrong |= result.reason != FACT_CONFLICT;
                        else wrong |= result.reason != (kind == 1 ? FACT_SUPPORTED : FACT_UNKNOWN)
                                      || strcmp(result.text, expected);
                        /* An impossible inventory must also be disclosed
                         * when the question asks for just one field. */
                        fact_check("How many red hats does the Hall have?", src, 2, 1, &result);
                        assert(result.sources == 3);
                        if (!kind) wrong |= result.reason != FACT_CONFLICT || !strstr(result.text, "conflict");
                        else wrong |= result.reason != (kind == 1 ? FACT_SUPPORTED : FACT_UNKNOWN)
                                      || strcmp(result.text, part);
                        fact_check("How many hats does the Hall have?", src, 2, 1, &result);
                        assert(result.sources == 3);
                        if (!kind) wrong |= result.reason != FACT_CONFLICT || !strstr(result.text, "conflict");
                        else wrong |= result.reason != FACT_SUPPORTED || strcmp(result.text, total);
                    }
                    if (wrong) {
                        if (!errors[kind]) printf("first mismatch: %s %s -> %s\n", stock, rule, first.text);
                        ++errors[kind];
                    }
                }
            }
        }
    }
    printf("reports impossible %u, unique %u, ambiguous %u; errors %u, %u, %u; two orders\n",
           counts[0], counts[1], counts[2], errors[0], errors[1], errors[2]);
    return !diagnostic && (errors[0] || errors[1] || errors[2]);
}
