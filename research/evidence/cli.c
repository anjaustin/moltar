#include "moltar_evidence.h"
#include "text.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_CANDIDATES = 5 };

static void usage(FILE *out) {
    fputs("Usage: moltar-evidence --lexical|--guarded QUESTION PASSAGE [PASSAGE ...] (1-5 passages)\n"
          "       moltar-evidence --aligned F0 F1 ... F17 (one precomputed vector)\n", out);
}

int main(int argc, char **argv) {
    int32_t margins[MAX_CANDIDATES];
    const char *passages[MAX_CANDIDATES];
    int guarded = argc > 1 && !strcmp(argv[1], "--guarded");
    size_t count;
    int profile;
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        usage(stdout);
        return 0;
    }
    if (argc >= 4 && argc <= MAX_CANDIDATES+3 && (guarded || !strcmp(argv[1], "--lexical"))) {
        profile = MEV_LEXICAL_V1;
        count = (size_t)argc-3;
        for (size_t i = 0; i < count; ++i) {
            passages[i] = argv[3+i];
            if (!mev_valid_text(argv[3+i])) {
                fputs("Invalid passage\n", stderr);
                return 1;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            int status = mev_evaluate(profile, mev_lexical, NULL, argv[2], argv[3+i], &margins[i]);
            if (status == MEV_BYPASS) {
                puts("{\"profile\":\"lexical-v1\",\"margins\":[],\"decision\":\"bypass\",\"selected\":null}");
                return ferror(stdout) || fflush(stdout) != 0;
            }
            if (status != MEV_OK) {
                fputs("Invalid question or passage\n", stderr);
                return 1;
            }
        }
    } else if (argc == MEV_ALIGNED_DIM+2 && !strcmp(argv[1], "--aligned")) {
        profile = MEV_ALIGNED_V1;
        count = 1;
        double values[MEV_ALIGNED_DIM];
        for (size_t i = 0; i < MEV_ALIGNED_DIM; ++i) {
            char *end;
            errno = 0;
            values[i] = strtod(argv[2+i], &end);
            if (errno || end == argv[2+i] || *end) {
                fprintf(stderr, "Invalid feature %zu\n", i);
                return 1;
            }
        }
        if (mev_score(profile, values, MEV_ALIGNED_DIM, margins) != MEV_OK) {
            fputs("Invalid aligned feature vector\n", stderr);
            return 1;
        }
    } else {
        usage(stderr);
        return 1;
    }
    size_t selected;
    int action = guarded ? mev_decide_guarded(profile, argv[2], passages, margins, count, &selected)
                         : mev_decide(profile, margins, count, &selected);
    if (action != MEV_SELECT && action != MEV_DEFER && action != MEV_ABSTAIN) return 1;
    printf("{\"profile\":\"%s\",\"margins\":[", profile == MEV_ALIGNED_V1 ? "aligned-v1" : "lexical-v1");
    for (size_t i = 0; i < count; ++i) printf("%s%" PRId32, i ? "," : "", margins[i]);
    if (action == MEV_SELECT)
        printf("],\"decision\":\"select\",\"selected\":%zu}\n", selected);
    else
        printf("],\"decision\":\"%s\",\"selected\":null}\n", action == MEV_DEFER ? "defer" : "abstain");
    return ferror(stdout) || fflush(stdout) != 0;
}
