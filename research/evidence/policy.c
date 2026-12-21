#include "moltar_evidence.h"
#include "evidence_weights.h"
#include "lexical_weights.h"

int mev_decide(int profile, const int32_t *margins, size_t count, size_t *selected) {
    if (!margins || !count || !selected) return MEV_ERROR;
    int low, high;
    if (profile == MEV_ALIGNED_V1) {
        low = EVIDENCE_DEFER_MIN;
        high = EVIDENCE_DEFER_MAX;
    } else if (profile == MEV_LEXICAL_V1) {
        low = LEXICAL_DEFER_MIN;
        high = LEXICAL_DEFER_MAX;
    } else {
        return MEV_ERROR;
    }
    size_t best = 0;
    for (size_t i = 0; i < count; ++i) {
        if (margins[i] < -1000000000 || margins[i] > 1000000000) return MEV_ERROR;
        if (margins[i] > margins[best]) best = i;
    }
    if (margins[best] < low) return MEV_ABSTAIN;
    if (margins[best] <= high) return MEV_DEFER;
    *selected = best;
    return MEV_SELECT;
}
