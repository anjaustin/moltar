#ifndef MOLTAR_COLBERT_EVIDENCE_H
#define MOLTAR_COLBERT_EVIDENCE_H

#include "colbert.h"
#include "../evidence/moltar_evidence.h"

_Static_assert(COLBERT_MAX_QTOKENS == MEV_MAX_MATCHES, "question token limit");
_Static_assert(COLBERT_MAX_DTOKENS == MEV_MAX_DOC_ROWS, "document token limit");

/* Borrow just the question rows, excluding the tag, instructions and padding. */
typedef struct {
    uint64_t encoder;
    const colbert_match *matches;
    int count;
} colbert_evidence;

static inline int colbert_provider(const char *question, const char *document,
                                   const void *context, double *x) {
    const colbert_evidence *source = context;
    if (!source || !source->matches || source->count < 1 ||
        source->count > MEV_MAX_MATCHES) return MEV_ERROR;
    mev_match matches[MEV_MAX_MATCHES];
    for (int i = 0; i < source->count; ++i)
        matches[i] = (mev_match){source->matches[i].cosine, source->matches[i].row};
    mev_alignment input = {source->encoder, matches, (size_t)source->count};
    return mev_aligned(question, document, &input, x);
}

#endif
