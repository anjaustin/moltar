#include "moltar_evidence.h"
#include "text.h"
#include "words.h"
#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "Moltar Evidence requires IEEE nonfinite checks; disable fast-math and finite-math-only"
#endif

/* Keep the subject and the value in the same sentence. A number in a
 * different sentence must not turn subject overlap into joint coverage. */
static void sentence(const request *q, const char *s, const char *end, double *x) {
    int number = 0, negative = 0, past = 0, current = 0;
    int matched[MEV_MAX_MATCHES] = {0};
    int kind = q->type == PRICE && (contains(s,end,"$") || contains(s,end,"€") || contains(s,end,"£"));
    if (q->type == TEMPERATURE && contains(s,end,"°")) kind = 1;
    word w;
    while (next_word(&s, end, &w)) {
        number |= digit(*w.p) ||
                  among(w, "zero one two three four five six seven eight nine ten eleven twelve "
                           "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
                           "thirty forty fifty sixty seventy eighty ninety hundred thousand");
        kind |= unit(w) == q->type;
        negative |= among(w, "no not never unknown unspecified unconfirmed");
        past |= among(w, "previously formerly originally earlier prior");
        current |= among(w, "correction now currently updated latest");
        w = stem(w);
        for (int i = 0; i < q->n; ++i)
            matched[i] |= equal(w, q->terms[i]);
    }
    int hits = 0;
    for (int i = 0; i < q->n; ++i) hits += matched[i];
    double coverage = (double)hits / q->n;
    int typed = number && (kind || q->type == COUNT);
    x[0] = fmax(x[0], typed);
    x[1] = fmax(x[1], coverage);
    x[2] = fmax(x[2], number);
    if (typed && (x[3] == 0 || coverage > x[4])) {
        x[3] = hits > 0;
        x[4] = coverage;
        x[5] = matched[0];
        x[6] = matched[q->n-1];
        x[7] = negative;
        x[8] = q->past ? current : past;
        x[9] = q->past ? past : current;
    }
}

int mev_lexical(const char *question, const char *document, const void *context, double *x) {
    if (context || !x || !mev_valid_text(question) || !mev_valid_text(document)) return MEV_ERROR;
    const char *mark = strchr(question, '?');
    if (mark && strchr(mark+1, '?')) return MEV_BYPASS;
    request q = parse_question(question);
    if (!q.type) return MEV_BYPASS;
    memset(x, 0, MEV_LEXICAL_DIM * sizeof(*x));
    for (const char *s = document; *s;) {
        const char *end = sentence_end(s);
        if (end > s) sentence(&q, s, end, x);
        s = *end ? end+1 : end;
    }
    return MEV_LEXICAL_DIM;
}

int mev_aligned(const char *question, const char *document, const void *context, double *x) {
    const mev_alignment *input = context;
    if (!input || input->encoder != mev_encoder_id() || !input->matches ||
        !input->count || input->count > MEV_MAX_MATCHES) return MEV_ERROR;
    const mev_match *matches = input->matches;
    int count = (int)input->count;
    double sum = 0, sq = 0, low = DBL_MAX, high = -DBL_MAX, displacement = 0;
    int distinct = 0;
    for (int i = 0; i < count; ++i) {
        double v = matches[i].cosine;
        /* The two float normalization steps can round a perfect match above 1. */
        if (!isfinite(v) || fabs(v) > 1 + 4*FLT_EPSILON ||
            matches[i].row < 0 || matches[i].row >= MEV_MAX_DOC_ROWS) return MEV_ERROR;
        sum += v;
        sq += v*v;
        low = fmin(low, v);
        high = fmax(high, v);
        int first = 1;
        for (int j = 0; j < i; ++j) first &= matches[i].row != matches[j].row;
        distinct += first;
        if (i) displacement += fabs((double)matches[i].row - matches[i-1].row);
    }
    int status = mev_lexical(question, document, NULL, x);
    if (status != MEV_LEXICAL_DIM) return status;
    double mean = sum / count;
    double *a = x + MEV_LEXICAL_DIM;
    a[0] = mean;
    a[1] = low;
    a[2] = high;
    a[3] = sqrt(fmax(0, sq/count - mean*mean));
    a[4] = (double)distinct / count;
    a[5] = log1p(displacement / count);
    a[6] = x[0] * mean;
    a[7] = x[4] * mean;
    return MEV_ALIGNED_DIM;
}
