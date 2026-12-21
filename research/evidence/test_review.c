#include "examples/review.h"
#include <assert.h>
#include <stdio.h>

static void check(int profile, int32_t low) {
    const char *q = "How long does the tunnel inspection take?";
    const char *docs[] = {"The tunnel inspection takes 52 minutes.",
                          "Inspectors need 34 minutes to check the tunnel."};
    int32_t margins[] = {5002, low};
    size_t index = SIZE_MAX;
    assert(review_decision(profile, q, docs, margins, 2, 1, &index) == MEV_ERROR);
    assert(review_decision(profile, q, docs, margins, 2, 2, NULL) == MEV_ERROR);
    assert(review_decision(profile, q, docs, margins, 1, SIZE_MAX, &index) == MEV_DEFER);
    assert(review_decision(profile, q, docs, margins, 1, 2, &index) == MEV_DEFER);
    assert(review_decision(profile, q, docs, margins, 2, 2, &index) == MEV_DEFER);
    assert(review_decision(profile, "Who?", docs, margins, 2, 2, &index) == MEV_BYPASS);
    margins[1] = 5002;
    assert(review_decision(profile, q, docs, margins, 2, 2, &index) == MEV_ABSTAIN);
    assert(index == SIZE_MAX);
    docs[1] = docs[0];
    assert(review_decision(profile, q, docs, margins, 2, 2, &index) == MEV_SELECT && index == 0);
    docs[1] = "The tunnel inspection is scheduled for May.";
    margins[1] = low - 1;
    index = SIZE_MAX;
    assert(review_decision(profile, q, docs, margins, 2, 2, &index) == MEV_SELECT && index == 0);
}

int main(void) {
    check(MEV_ALIGNED_V1, -1726);
    check(MEV_LEXICAL_V1, -1061);
    puts("PASS: caller review for incomplete sources and uncertain alternatives");
    return 0;
}
