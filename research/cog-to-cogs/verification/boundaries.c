/* Model-free tests of the logical operations, independent of English fixtures.
 * Compile with facts.c. No generation, retrieval or saved judgments. */
#include "../../memory/facts.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void clocks(void) {
    char table[128], left[1440][6];
    for (int i = 0; i < 1440; ++i)
        snprintf(left[i], sizeof(left[i]), "%02d:%02d", i/60, i%60);
    fact_source src[] = {{"Bus Cedar goes to Mill, and bus Plum goes to Fort.", 0}, {table, 0}};
    unsigned checked = 0, ties = 0;
    for (int i = 0; i < 1440; ++i) {
        for (int j = 0; j < 1440; ++j) {
            snprintf(table, sizeof(table), "On today's schedule Plum leaves at %s and Cedar at %s.", left[i], left[j]);
            int cmp = strcmp(left[i], left[j]);
            for (int last = 0; last < 2; ++last) {
                fact_result r;
                const char *q = last ? "Which bus leaves last and where does it go?" :
                                       "Which bus leaves first and where does it go?";
                fact_check(q, src, 2, 1, &r);
                if (!cmp) {
                    assert(r.reason == FACT_TIE && r.sources == 2);
                    ++ties;
                } else {
                    const char *expected = last ?
                        (cmp > 0 ? "Bus Plum leaves last and goes to Fort." : "Bus Cedar leaves last and goes to Mill.") :
                        (cmp > 0 ? "Bus Cedar leaves first and goes to Mill." : "Bus Plum leaves first and goes to Fort.");
                    assert(r.reason == FACT_SUPPORTED && r.sources == 3 && !strcmp(r.text, expected));
                }
                ++checked;
            }
        }
    }
    printf("%u complete comparisons, including %u ties\n", checked, ties);
}

static unsigned members(unsigned bits) {
    unsigned n = 0;
    for (; bits; bits >>= 1) n += bits & 1;
    return n;
}

static void counts(void) {
    char stock[160], coverage[160], expected[160];
    const char *q = "How many nuts does the Box have, and how many are black?";
    fact_source src[] = {{stock, 0}, {coverage, 0}};
    unsigned checked = 0;
    for (unsigned a = 0; a < 256; ++a) {
        for (unsigned b = 0; b < 256; ++b) {
            snprintf(stock, sizeof(stock), "The Box holds %u black nuts and %u flat nuts.", members(a), members(b));
            snprintf(coverage, sizeof(coverage), "The flat and black groups cover all nuts at the Box. Exactly %u belong to both groups.", members(a & b));
            snprintf(expected, sizeof(expected), "The Box has %u nuts in total. The Box has %u black nuts.", members(a | b), members(a));
            fact_result r;
            fact_check(q, src, 2, 1, &r);
            assert(r.reason == FACT_SUPPORTED && r.sources == 3 && !strcmp(r.text, expected));
            fact_check(q, src, 1, 1, &r);
            assert(r.reason == FACT_UNKNOWN && r.sources == 1 && strstr(r.text, "cannot be determined"));
            ++checked;
        }
    }
    printf("%u pairs of sets, each with and without coverage and overlap\n", checked);
}

static void mutations(void) {
    static const char *const qs[] = {
        "When does bus U depart?", "Where does bus Q go?", "How heavy is the dark sample in grams?",
        "What is the current monthly fee at Rue?", "Which cabin is Nico staying in?",
        "How many chairs does the Bank have?", "Which language is today's tour in?"
    };
    static const char *const docs[] = {
        "On today's schedule U leaves at 00:09 and Q at 08:08. The times are confirmed. The bus labels in this timetable are reversed.",
        "Bus Q goes to Acre.", "Dark sample: 9.001 kg.", "The current monthly fee at Rue is $12345678.",
        "Nico is staying in the Fog cabin.", "The Bank has 2 chairs in total.", "Today is 15 September."
    };
    unsigned checked = 0;
    for (size_t i = 0; i < sizeof(qs)/sizeof(*qs); ++i) {
        char buf[4096];
        fact_source src[] = {{buf, 0}, {"The tour is given in Dutch on even dates and Greek on odd dates.", 0}};
        int n = i == 6 ? 2 : 1;
        fact_result r;
        strcpy(buf, docs[i]);
        fact_check(qs[i], src, n, 1, &r);
        assert(r.reason == FACT_SUPPORTED);
        char answer[sizeof(r.text)];
        strcpy(answer, r.text);
        for (size_t j = 0; j < strlen(answer); ++j) {
            char c = answer[j];
            answer[j] = '~';
            assert(!strcmp(fact_decision(&r, answer), "replace"));
            answer[j] = c;
            ++checked;
        }
        for (size_t j = 0; j < strlen(docs[i]); ++j) {
            strcpy(buf, docs[i]);
            buf[j] = '\n';
            fact_check(qs[i], src, n, 1, &r);
            assert(r.reason == FACT_SOURCE && !r.sources);
            ++checked;
        }
        strcpy(buf, docs[i]);
        strcat(buf, " Unless cancelled.");
        fact_check(qs[i], src, n, 1, &r);
        assert(r.reason == FACT_SOURCE && !r.sources);
        ++checked;
    }
    printf("%u malformed sources and altered drafts rejected\n", checked);
}

int main(void) {
    mutations();
    counts();
    clocks();
    return 0;
}
