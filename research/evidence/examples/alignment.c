#include "moltar_evidence.h"

int score_matches(uint64_t encoder, const mev_match *matches, size_t count,
                  const char *question, const char *passage, int32_t *margin) {
    const mev_alignment input = {encoder, matches, count};
    return mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &input, question, passage, margin);
}
