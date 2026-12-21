#include "moltar_evidence.h"
#include <stdio.h>

int main(void) {
    const char *question = "How much is the pass?";
    const char *passages[] = {"The pass is valid on Friday.", "The pass costs 12 dollars."};
    int32_t margins[2];
    for (size_t i = 0; i < 2; ++i) {
        int rc = mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL,
                              question, passages[i], &margins[i]);
        if (rc == MEV_BYPASS) { puts("Unsupported question"); return 0; }
        if (rc != MEV_OK) return 1;
    }
    size_t selected;
    switch (mev_decide(MEV_LEXICAL_V1, margins, 2, &selected)) {
        case MEV_SELECT:  puts(passages[selected]); break;
        case MEV_DEFER:   puts("Review the candidates"); break;
        case MEV_ABSTAIN: puts("No strong match"); break;
        default: return 1;
    }
    return 0;
}
