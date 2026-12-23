/* Calculation ceiling. Inputs are signed yardages; negatives mean misses. */
#include "semantic.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef NDEBUG
#error "This measurement probe requires assertions"
#endif

int main(void) {
    unsigned n;
    while (scanf("%u",&n) == 1) {
        assert(n && n <= MAX_FACTS);
        fact facts[MAX_FACTS] = {0};
        for (unsigned i=0; i<n; ++i) {
            int val;
            assert(scanf("%d",&val) == 1 && val >= -99 && val <= 99 && val);
            facts[i].state = val < 0 ? MISSED : MADE;
            facts[i].value = (unsigned)abs(val);
        }
        for (int op=MINIMUM; op<=RANGE; ++op)
            printf("%d%c",calculate(op,facts,n),op == RANGE ? '\n' : ' ');
    }
    assert(feof(stdin));
}
