#include "moltar_evidence.h"
#include "evidence_weights.h"
#include "lexical_weights.h"
#include "text.h"
#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "Moltar Evidence requires IEEE nonfinite checks; disable fast-math and finite-math-only"
#endif

uint64_t mev_encoder_id(void) {
    return EVIDENCE_MODEL;
}

/* Both fractions count hits in the same list of at most 32 subject terms.
 * First and last refer to the same term when there is only one. */
static int valid_coverage(const double *x) {
    if (x[4] == 1) return x[5] && x[6];
    if (x[4] == 0 && (x[1] == 0 || x[1] == 1)) return 1;
    for (int n = 2; n <= MEV_MAX_MATCHES; ++n) {
        double all = x[1] * n, joint = x[4] * n;
        int hits = (int)(joint + .5);
        if (fabs(all - (int)(all + .5)) > 4 * FLT_EPSILON * n ||
            fabs(joint - hits) > 4 * FLT_EPSILON * n) continue;
        int ends = (int)(x[5] + x[6]);
        if ((all >= .5) == (x[1] > 0) && (hits > 0) == (x[4] > 0) &&
            hits >= ends && hits <= n - 2 + ends)
            return 1;
    }
    return 0;
}

/* Test for a common token count. The extrema must each occur at least
 * once, distinct rows require movement, and row travel is integral. */
static int valid_alignment(const double *a) {
    const double eps = 4 * FLT_EPSILON;
    double left = a[0] - a[1], right = a[2] - a[0];
    if (left < -eps || right < -eps || a[3] < 0 ||
        a[3] > (a[2] - a[1])/2 + eps ||
        a[3]*a[3] > (left + eps)*(right + eps) + 32*DBL_EPSILON) return 0;
    double step = expm1(a[5]);
    for (int n = 1; n <= MEV_MAX_MATCHES; ++n) {
        double rows = a[4] * n;
        int distinct = (int)(rows + .5);
        if (!distinct || fabs(rows - distinct) > eps*n) continue;
        double travel = step*n;
        int distance = (int)(travel + .5);
        if (fabs(travel - distance) > eps*(travel + n) ||
            distance < distinct-1 || distance > (n-1)*(MEV_MAX_DOC_ROWS-1) ||
            (distinct == 1) != (a[5] == 0)) continue;
        if (n == 1) {
            if (left == 0 && right == 0 && a[3] == 0) return 1;
            continue;
        }
        /* A minimum and maximum constrain the remaining n-2 values.
         * Their smallest sum of squared deviations is attained when equal. */
        if (left*n + eps*n < left + right || right*n + eps*n < left + right) continue;
        double sum = left*left + right*right;
        if (n > 2) sum += (left-right)*(left-right)/(n-2);
        if (sum <= n * (a[3]+eps)*(a[3]+eps)) return 1;
    }
    return 0;
}

static int valid_features(const double *x, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(x[i])) return 0;
        if (i < MEV_LEXICAL_DIM) {
            if (x[i] < 0 || x[i] > 1) return 0;
            if (i != 1 && i != 4 && x[i] != 0 && x[i] != 1) return 0;
        }
    }
    /* A typed sentence needs a number; its subject coverage cannot exceed
     * the maximum over all sentences. Reject inconsistent cached features. */
    if (x[0] > x[2] || x[3] > x[0] || x[4] > x[1] || (x[4] > 0) != (x[3] > 0) ||
        x[5] > x[3] || x[6] > x[3] || x[7] > x[0] || x[8] > x[0] || x[9] > x[0])
        return 0;
    if (!valid_coverage(x)) return 0;
    if (count == MEV_LEXICAL_DIM) return 1;
    const double *a = x + MEV_LEXICAL_DIM;
    const double eps = 4 * FLT_EPSILON;
    return a[1] >= -1-eps && a[1] <= a[2] && a[2] <= 1+eps &&
           a[0] >= -1-eps && a[0] <= 1+eps &&
           a[4] >= 1.0/(double)MEV_MAX_MATCHES && a[4] <= 1 &&
           a[5] >= 0 && a[5] <= log((double)MEV_MAX_DOC_ROWS) &&
           fabs(a[6] - x[0]*a[0]) <= eps && fabs(a[7] - x[4]*a[0]) <= eps &&
           valid_alignment(a);
}

int mev_score(int profile, const double *x, size_t count, int32_t *margin) {
    if (!x || !margin) return MEV_ERROR;
    const double *weights;
    double score;
    if (profile == MEV_ALIGNED_V1 && count == MEV_ALIGNED_DIM) {
        weights = evidence_weight;
        score = evidence_bias;
    } else if (profile == MEV_LEXICAL_V1 && count == MEV_LEXICAL_DIM) {
        weights = lexical_weight;
        score = lexical_bias;
    } else {
        return MEV_ERROR;
    }
    if (!valid_features(x, count)) return MEV_ERROR;
    for (size_t i = 0; i < count; ++i) score += x[i] * weights[i];
    if (!isfinite(score) || fabs(score) > 1e6) return MEV_ERROR;
    double scaled = floor(score * 1000);
    *margin = (int32_t)scaled;
    return MEV_OK;
}

int mev_evaluate(int profile, mev_provider provider, const void *context,
                 const char *question, const char *passage, int32_t *margin) {
    if (!provider || !margin || !mev_valid_text(question) || !mev_valid_text(passage) ||
        (profile != MEV_ALIGNED_V1 && profile != MEV_LEXICAL_V1)) return MEV_ERROR;
    /* A provider that accidentally omits a value must fail validation. */
    double x[MEV_ALIGNED_DIM];
    for (size_t i = 0; i < MEV_ALIGNED_DIM; ++i) x[i] = NAN;
    int count = provider(question, passage, context, x);
    if (count == MEV_BYPASS) return MEV_BYPASS;
    if (count < 0) return MEV_ERROR;
    return mev_score(profile, x, (size_t)count, margin);
}
