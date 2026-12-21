#ifndef MOLTAR_EXAMPLE_REVIEW_H
#define MOLTAR_EXAMPLE_REVIEW_H

#include "../moltar_evidence.h"
#include <string.h>

/* Caller policy for a small, enumerated collection. Verify distinct source
 * IDs and a common snapshot before calling. Use SIZE_MAX for an unknown
 * total. A deferral requires review; do not generate from it. */
static inline int review_decision(int profile, const char *question,
                                  const char *const *passages, const int32_t *margins,
                                  size_t count, size_t total, size_t *selected) {
    if (!selected || count > total) return MEV_ERROR;
    size_t best;
    int action = mev_decide_guarded(profile, question, passages, margins, count, &best);
    if (action != MEV_SELECT) return action;
    if (total == SIZE_MAX || count != total) return MEV_DEFER;
    for (size_t i = 0; i < count; ++i) {
        if (i == best || !strcmp(passages[i], passages[best])) continue;
        size_t unused;
        int other = mev_decide(profile, margins+i, 1, &unused);
        if (other == MEV_ERROR) return MEV_ERROR;
        if (other != MEV_ABSTAIN) return MEV_DEFER;
    }
    *selected = best;
    return MEV_SELECT;
}

#endif
